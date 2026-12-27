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

namespace ascrip {

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_hist_slice(__gm__ int32_t *topk_indices,
    __gm__ int32_t *local_hist, __ubuf__ int32_t *hist_ub, int32_t vid, int32_t V, int32_t h_cur, int32_t E_per_h,
    int32_t Eh_pad, int32_t S_topk, int32_t r_s_lo, int32_t i_lo, int32_t i_hi, int32_t is_first, int32_t H,
    int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id();
    const int32_t dst_base = ((h_cur * V) + vid) * Eh_pad;
    if (is_first != 0) {
        for (int32_t e = t; e < E_per_h; e += 256) {
            hist_ub[e] = (int32_t)(0);
        }
    } else {
        for (int32_t e_1 = t; e_1 < E_per_h; e_1 += 256) {
            const int32_t prev = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                local_hist + (dst_base + e_1));
            hist_ub[e_1] = (int32_t)(prev);
        }
    }
    simt::barrier();
    const int32_t src_base = (h_cur * S_topk) + (r_s_lo * 8);
    const int32_t add_2 = i_lo + t;
    for (int32_t i = add_2; i < i_hi; i += 256) {
        const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            topk_indices + (src_base + i));
        if (e_id >= 0) {
            if (e_id < E_per_h) {
                const int32_t atomic = simt::atomic_add(hist_ub + (e_id), (int32_t)(1));
            }
        }
    }
    simt::barrier();
    for (int32_t e_2 = t; e_2 < E_per_h; e_2 += 256) {
        const int32_t val = hist_ub[e_2];
        __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            local_hist + (dst_base + e_2), (int32_t)(val));
    }
    simt::barrier();
    simt::threadfence();
}

__simt_vf__ __launch_bounds__(64) inline void simt_mx_route_scan1(__gm__ int32_t *local_hist, __gm__ int32_t *core_base,
    __gm__ int32_t *expert_counts, int32_t vid, int32_t V, int32_t H, int32_t E_per_h, int32_t Eh_pad, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id();
    const int32_t lane = t & 15;
    const int32_t grp = t >> 4;
    const int32_t idiv_3 = Eh_pad / 16;
    const int32_t idiv_4 = Eh_pad % 16;
    const bool idiv_5 = idiv_4 != 0;
    const bool idiv_6 = Eh_pad < 0;
    const bool idiv_8 = idiv_6 != false;
    const bool idiv_9 = idiv_5 && idiv_8;
    const int32_t idiv_10 = (idiv_9) ? (1) : (0);
    const int32_t n_ec = idiv_3 - idiv_10;
    const int32_t total_ck = H * n_ec;
    const int32_t ck_stride = 4 * V;
    const int32_t add = vid + (grp * V);
    for (int32_t ck = add; ((ck_stride) > 0 ? ck < total_ck : ck > total_ck); ck += ck_stride) {
        const int32_t idiv_11 = ck / n_ec;
        const int32_t idiv_12 = ck % n_ec;
        const bool idiv_13 = idiv_12 != 0;
        const bool idiv_14 = ck < 0;
        const bool idiv_15 = n_ec < 0;
        const bool idiv_16 = idiv_14 != idiv_15;
        const bool idiv_17 = idiv_13 && idiv_16;
        const int32_t idiv_18 = (idiv_17) ? (1) : (0);
        const int32_t h = idiv_11 - idiv_18;
        const int32_t e_blk = (ck - (h * n_ec)) * 16;
        const int32_t e = e_blk + lane;
        if (e < E_per_h) {
            const int32_t h_base = ((h * V) * Eh_pad) + e;
            int32_t acc_2_state = 0;
            for (int32_t v = 0; v < V; v += 1) {
                const int32_t acc_carry = (int32_t)(acc_2_state);
                const int32_t idx = h_base + (v * Eh_pad);
                const int32_t cnt =
                    simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(local_hist + (idx));
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (idx), (int32_t)(acc_carry));
                acc_2_state = acc_carry + cnt;
            }
            const int32_t acc_2 = (int32_t)(acc_2_state);
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_counts + ((h * Eh_pad) + e), (int32_t)(acc_2));
        }
    }
    simt::threadfence();
}

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_sched(__gm__ int32_t *expert_counts,
    __gm__ int32_t *expert_offsets, __gm__ int32_t *tile_base_ws, __gm__ int32_t *tile_sched, int32_t vid, int32_t V,
    int32_t H, int32_t E_per_h, int32_t Eh_pad, int32_t T_cap) {
    const int32_t t = (int32_t)simt::thread_id();
    const int32_t total_fe = H * E_per_h;
    for (int32_t fe = vid; ((V) > 0 ? fe < total_fe : fe > total_fe); fe += V) {
        const int32_t idiv_19 = fe / E_per_h;
        const int32_t idiv_20 = fe % E_per_h;
        const bool idiv_21 = idiv_20 != 0;
        const bool idiv_22 = fe < 0;
        const bool idiv_23 = E_per_h < 0;
        const bool idiv_24 = idiv_22 != idiv_23;
        const bool idiv_25 = idiv_21 && idiv_24;
        const int32_t idiv_26 = (idiv_25) ? (1) : (0);
        const int32_t h_fe = idiv_19 - idiv_26;
        const int32_t e_fe = fe - (h_fe * E_per_h);
        const int32_t idx_fe = (h_fe * Eh_pad) + e_fe;
        const int32_t cnt_fe =
            simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(expert_counts + (idx_fe));
        if (cnt_fe > 0) {
            const int32_t base_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_offsets + (idx_fe));
            const int32_t tbase_fe =
                simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(tile_base_ws + (idx_fe));
            const int32_t sub = (cnt_fe + 256) - 1;
            const int32_t idiv_27 = sub / 256;
            const int32_t idiv_28 = sub % 256;
            const bool idiv_29 = idiv_28 != 0;
            const bool idiv_30 = sub < 0;
            const bool idiv_32 = idiv_30 != false;
            const bool idiv_33 = idiv_29 && idiv_32;
            const int32_t idiv_34 = (idiv_33) ? (1) : (0);
            const int32_t n_t_fe = idiv_27 - idiv_34;
            for (int32_t t_step = t; t_step < n_t_fe; t_step += 256) {
                const int32_t m_off = t_step * 256;
                const int32_t rem_m = cnt_fe - m_off;
                const bool cmp_1 = rem_m < 256;
                int32_t vm_1_state = 0;
                if (cmp_1) {
                    vm_1_state = rem_m;
                } else {
                    vm_1_state = 256;
                }
                const int32_t vm_1 = (int32_t)(vm_1_state);
                const int32_t ts4 = (tbase_fe + t_step) * 4;
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4), (int32_t)(fe));
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 1), (int32_t)(h_fe));
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 2), (int32_t)(base_fe + m_off));
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 3), (int32_t)(vm_1));
            }
        }
    }
    simt::threadfence();
}

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_scatter_slice(__gm__ int32_t *topk_indices,
    __gm__ int32_t *core_base, __gm__ int32_t *expert_offsets, __gm__ int32_t *row_to_sorted_pos,
    __gm__ int32_t *sorted_token_row, __ubuf__ int32_t *cur_ub, int32_t vid, int32_t V, int32_t h_scat, int32_t H,
    int32_t E_per_h, int32_t Eh_pad, int32_t S_topk, int32_t S_pad_topk, int32_t r_s_lo, int32_t i_lo, int32_t i_hi,
    int32_t is_first, int32_t is_last, int32_t VH, int32_t N_cap) {
    const int32_t t = (int32_t)simt::thread_id();
    if (i_lo < i_hi) {
        const int32_t cb_base = ((h_scat * V) + vid) * Eh_pad;
        if (is_first != 0) {
            const int32_t eo_base = h_scat * Eh_pad;
            for (int32_t e = t; e < E_per_h; e += 256) {
                const int32_t c_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (cb_base + e));
                const int32_t o_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    expert_offsets + (eo_base + e));
                cur_ub[e] = (int32_t)(c_val + o_val);
            }
        } else {
            for (int32_t e_1 = t; e_1 < E_per_h; e_1 += 256) {
                const int32_t c_val_1 = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (cb_base + e_1));
                cur_ub[e_1] = (int32_t)(c_val_1);
            }
        }
        simt::barrier();
        const int32_t mul_2 = r_s_lo * 8;
        const int32_t src_base = (h_scat * S_topk) + mul_2;
        const int32_t r2s_base = (h_scat * S_pad_topk) + mul_2;
        const int32_t add_5 = i_lo + t;
        for (int32_t i = add_5; i < i_hi; i += 256) {
            const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                topk_indices + (src_base + i));
            if (e_id >= 0) {
                if (e_id < E_per_h) {
                    const int32_t pos = simt::atomic_add(cur_ub + (e_id), (int32_t)(1));
                    const int32_t idiv_35 = i / 8;
                    const int32_t idiv_36 = i % 8;
                    const bool idiv_37 = idiv_36 != 0;
                    const bool idiv_38 = i < 0;
                    const bool idiv_40 = idiv_38 != false;
                    const bool idiv_41 = idiv_37 && idiv_40;
                    const int32_t idiv_42 = (idiv_41) ? (1) : (0);
                    const int32_t div = idiv_35 - idiv_42;
                    const int32_t row_id = ((r_s_lo + div) * H) + h_scat;
                    __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                        row_to_sorted_pos + (r2s_base + i), (int32_t)(pos));
                    __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                        sorted_token_row + (pos), (int32_t)(row_id));
                } else {
                    __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                        row_to_sorted_pos + (r2s_base + i), (int32_t)(-1));
                }
            } else {
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    row_to_sorted_pos + (r2s_base + i), (int32_t)(-1));
            }
        }
        simt::barrier();
        if (is_last == 0) {
            for (int32_t e_2 = t; e_2 < E_per_h; e_2 += 256) {
                const int32_t cur_v = cur_ub[e_2];
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (cb_base + e_2), (int32_t)(cur_v));
            }
            simt::barrier();
        }
    }
    simt::threadfence();
}

__simt_vf__ __launch_bounds__(64) inline void simt_mx_inc_head0_done(__gm__ int32_t *head0_done_ws) {
    if ((int32_t)simt::thread_id() == 0) {
        const int32_t atomic = simt::atomic_add(head0_done_ws + (0), (int32_t)(1));
    }
    simt::barrier();
    simt::threadfence();
}

__simt_vf__ __launch_bounds__(64) inline void simt_mx_poll_head0_done(
    __gm__ int32_t *head0_done_ws, __ubuf__ int32_t *dst_ub) {
    if ((int32_t)simt::thread_id() == 0) {
        const int32_t v =
            simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(head0_done_ws + (0));
        dst_ub[0] = (int32_t)(v);
    }
    simt::barrier();
}

__aicore__ inline void vf_mx_quant_bf16_to_mxfp8_256(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 48);
            vector_u16 c_7fff;
            vbr(c_7fff, (uint16_t)((uint16_t)(32767)));
            vector_u32 c_254;
            vbr(c_254, (uint32_t)(254U));
            vector_bool m_vl8_bf = pset_b16(PAT_ALL);
            uint32_t m_vl8_bf_count = 8U;
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE);
            vector_bool m_lo1 = pset_b32(PAT_VL1);
            vector_u32 arange;
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER);
            vector_u32 idx_div16;
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_align s_state;
            __ubuf__ uint8_t *s_cur = dst_s;
            for (uint16_t r = 0; r < rows; r += 1) {
                const int32_t in_off = r * 256;
                const int32_t out_off = r * 128;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off)), 0, NORM);
                vector_u16 &reinterpret = (vector_u16 &)x0;
                vector_u16 bitwise_and;
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax;
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg0 = (vector_bf16 &)cgmax;
                vector_f32 cast;
                vcvt(cast, cg0, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, cg0, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm0;
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul;
                vmuls(mul, vm0, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_1 = (vector_u32 &)mul;
                vector_u32 add;
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right;
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_1;
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e0;
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub;
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left;
                vshls(shift_left, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_2 = (vector_f32 &)shift_left;
                vector_f32 inv0;
                vselr((vector_u32 &)inv0, (vector_u32 &)reinterpret_2, (vector_u32 &)idx_div16);
                vector_f32 cast_2;
                vcvt(cast_2, x0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_1;
                vmul(mul_1, cast_2, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_3;
                vcvt(cast_3, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe0 = (vector_u8 &)cast_3;
                vector_f32 cast_4;
                vcvt(cast_4, x0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_2;
                vmul(mul_2, cast_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_5;
                vcvt(cast_5, mul_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo0 = (vector_u8 &)cast_5;
                vector_u8 bitwise_or;
                vor(bitwise_or, qe0, qo0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_3 = (vector_u16 &)bitwise_or;
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_q_u16, out_off, PK_B32, pset_b8(PAT_ALL));
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off + 128)), 0, NORM);
                vector_u16 &reinterpret_4 = (vector_u16 &)x1;
                vector_u16 bitwise_and_1;
                vand(bitwise_and_1, reinterpret_4, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_1;
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg1 = (vector_bf16 &)cgmax_1;
                vector_f32 cast_6;
                vcvt(cast_6, cg1, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, cg1, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm1;
                vmax(vm1, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_3;
                vmuls(mul_3, vm1, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_5 = (vector_u32 &)mul_3;
                vector_u32 add_2;
                vadds(add_2, reinterpret_5, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_1;
                vshrs(shift_right_1, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_2;
                vmaxs(max_2, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e1;
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_1;
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_1;
                vshls(shift_left_1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_6 = (vector_f32 &)shift_left_1;
                vector_f32 inv1;
                vselr((vector_u32 &)inv1, (vector_u32 &)reinterpret_6, (vector_u32 &)idx_div16);
                vector_f32 cast_8;
                vcvt(cast_8, x1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_4;
                vmul(mul_4, cast_8, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_9;
                vcvt(cast_9, mul_4, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe1 = (vector_u8 &)cast_9;
                vector_f32 cast_10;
                vcvt(cast_10, x1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_5;
                vmul(mul_5, cast_10, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_11;
                vcvt(cast_11, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo1 = (vector_u8 &)cast_11;
                vector_u8 bitwise_or_1;
                vor(bitwise_or_1, qe1, qo1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_7 = (vector_u16 &)bitwise_or_1;
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_q_u16, out_off + 64, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13;
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e8_u32;
                vsel(e8_u32, reinterpret_8, broadcast_13, m_lo1);
                vector_u8 &reinterpret_10 = (vector_u8 &)e8_u32;
                vstus(s_state, (uint32_t)(8), (vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
            }
            vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp8_64_pair_half(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ float *g_f32, __ubuf__ float *u_f32, __ubuf__ float *cg_buf, __ubuf__ float *inv_buf,
    __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64);
        vector_bool m_vl8_f32 = pset_b32(PAT_VL8);
        const int32_t idiv_1 = rows + 1;
        const int32_t ceil_div = idiv_1 / 2;
        for (uint16_t p = 0; p < ceil_div; p += 1) {
            const int32_t off_b0 = p * 256;
            const int32_t off_b1 = off_b0 + 128;
            const int32_t off_f0 = p * 128;
            const int32_t off_f1 = off_f0 + 64;
            vector_bf16 load;
            vlds(load, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b0)), 0, NORM);
            vector_bf16 min_;
            vmins(min_, load, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g0;
            vmaxs(g0, min_, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_1;
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0)), 0, NORM);
            vector_bf16 min_1;
            vmins(min_1, load_1, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u0;
            vmaxs(u0, min_1, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_2;
            vlds(load_2, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b1)), 0, NORM);
            vector_bf16 min_2;
            vmins(min_2, load_2, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g1;
            vmaxs(g1, min_2, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_3;
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b1)), 0, NORM);
            vector_bf16 min_3;
            vmins(min_3, load_3, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u1;
            vmaxs(u1, min_3, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ge0;
            vcvt(ge0, g0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 go0;
            vcvt(go0, g0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ue0;
            vcvt(ue0, u0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 uo0;
            vcvt(uo0, u0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ge1;
            vcvt(ge1, g1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 go1;
            vcvt(go1, g1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ue1;
            vcvt(ue1, u1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 uo1;
            vcvt(uo1, u1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vmadd(ue0, ge0, ge0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(uo0, go0, go0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(ue1, ge1, ge1, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(uo1, go1, go1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul;
            vmuls(mul, ge0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ee0;
            vexp(ee0, mul, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_1;
            vmuls(mul_1, go0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 eo0;
            vexp(eo0, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_2;
            vmuls(mul_2, ge1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ee1;
            vexp(ee1, mul_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_3;
            vmuls(mul_3, go1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 eo1;
            vexp(eo1, mul_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add;
            vadds(add, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re0;
            vdiv(re0, ue0, add, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_1;
            vadds(add_1, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro0;
            vdiv(ro0, uo0, add_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_2;
            vadds(add_2, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re1;
            vdiv(re1, ue1, add_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_3;
            vadds(add_3, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro1;
            vdiv(ro1, uo1, add_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vector_f32 abs_;
            vabs(abs_, re0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_1;
            vabs(abs_1, ro0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_2;
            vmax(max_2, abs_, abs_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg0;
            vcgmax(cg0, max_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_2;
            vabs(abs_2, re1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_3;
            vabs(abs_3, ro1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_3;
            vmax(max_3, abs_2, abs_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg1;
            vcgmax(cg1, max_3, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_4 = p * 16;
            vsts((vector_u32 &)cg0, (__ubuf__ uint32_t *)(cg_buf + (mul_4)), 0, NORM_B32, m_vl8_f32);
            vsts((vector_u32 &)cg1, (__ubuf__ uint32_t *)(cg_buf + (mul_4 + 8)), 0, NORM_B32, m_vl8_f32);
        }
        mem_bar(VST_VLD);
        vector_u32 c_254;
        vbr(c_254, (uint32_t)(254U));
        vector_f32 l0;
        vlds(l0, (__ubuf__ float *)cg_buf, 0, NORM);
        vector_f32 l1;
        vlds(l1, (__ubuf__ float *)(cg_buf + (64)), 0, NORM);
        vector_u32 &reinterpret = (vector_u32 &)l0;
        vector_u32 &reinterpret_1 = (vector_u32 &)l1;
        vector_u32 deinterleave;
        vector_u32 deinterleave_1;
        vdintlv((vector_u32 &)deinterleave, (vector_u32 &)deinterleave_1, (vector_u32 &)reinterpret,
            (vector_u32 &)reinterpret_1);
        vector_f32 l2;
        vlds(l2, (__ubuf__ float *)(cg_buf + (128)), 0, NORM);
        vector_f32 l3;
        vlds(l3, (__ubuf__ float *)(cg_buf + (192)), 0, NORM);
        vector_u32 &reinterpret_2 = (vector_u32 &)l2;
        vector_u32 &reinterpret_3 = (vector_u32 &)l3;
        vector_u32 deinterleave_2;
        vector_u32 deinterleave_3;
        vdintlv((vector_u32 &)deinterleave_2, (vector_u32 &)deinterleave_3, (vector_u32 &)reinterpret_2,
            (vector_u32 &)reinterpret_3);
        vector_f32 l4;
        vlds(l4, (__ubuf__ float *)(cg_buf + (256)), 0, NORM);
        vector_f32 l5;
        vlds(l5, (__ubuf__ float *)(cg_buf + (320)), 0, NORM);
        vector_u32 &reinterpret_4 = (vector_u32 &)l4;
        vector_u32 &reinterpret_5 = (vector_u32 &)l5;
        vector_u32 deinterleave_4;
        vector_u32 deinterleave_5;
        vdintlv((vector_u32 &)deinterleave_4, (vector_u32 &)deinterleave_5, (vector_u32 &)reinterpret_4,
            (vector_u32 &)reinterpret_5);
        vector_f32 l6;
        vlds(l6, (__ubuf__ float *)(cg_buf + (384)), 0, NORM);
        vector_f32 l7;
        vlds(l7, (__ubuf__ float *)(cg_buf + (448)), 0, NORM);
        vector_u32 &reinterpret_6 = (vector_u32 &)l6;
        vector_u32 &reinterpret_7 = (vector_u32 &)l7;
        vector_u32 deinterleave_6;
        vector_u32 deinterleave_7;
        vdintlv((vector_u32 &)deinterleave_6, (vector_u32 &)deinterleave_7, (vector_u32 &)reinterpret_6,
            (vector_u32 &)reinterpret_7);
        vector_f32 &reinterpret_8 = (vector_f32 &)deinterleave;
        vector_f32 &reinterpret_9 = (vector_f32 &)deinterleave_1;
        vector_f32 max_4;
        vmax(max_4, reinterpret_8, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm0;
        vmuls(vm0, max_4, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_10 = (vector_f32 &)deinterleave_2;
        vector_f32 &reinterpret_11 = (vector_f32 &)deinterleave_3;
        vector_f32 max_5;
        vmax(max_5, reinterpret_10, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm1;
        vmuls(vm1, max_5, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_12 = (vector_f32 &)deinterleave_4;
        vector_f32 &reinterpret_13 = (vector_f32 &)deinterleave_5;
        vector_f32 max_6;
        vmax(max_6, reinterpret_12, reinterpret_13, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm2;
        vmuls(vm2, max_6, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_14 = (vector_f32 &)deinterleave_6;
        vector_f32 &reinterpret_15 = (vector_f32 &)deinterleave_7;
        vector_f32 max_7;
        vmax(max_7, reinterpret_14, reinterpret_15, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm3;
        vmuls(vm3, max_7, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_16 = (vector_u32 &)vm0;
        vector_u32 add_5;
        vadds(add_5, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right;
        vshrs(shift_right, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_8;
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e0;
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1;
        vector_u32 add_6;
        vadds(add_6, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_1;
        vshrs(shift_right_1, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_9;
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e1;
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2;
        vector_u32 add_7;
        vadds(add_7, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_2;
        vshrs(shift_right_2, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_10;
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e2;
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3;
        vector_u32 add_8;
        vadds(add_8, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_3;
        vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_11;
        vmaxs(max_11, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e3;
        vmins(e3, max_11, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub;
        vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv0;
        vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_1;
        vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv1;
        vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_2;
        vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv2;
        vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_3;
        vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv3;
        vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u8 &reinterpret_20 = (vector_u8 &)e0;
        vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)dst_s, 0, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_21 = (vector_u8 &)e1;
        vsts((vector_u8 &)reinterpret_21, (__ubuf__ uint8_t *)dst_s, 64, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_22 = (vector_u8 &)e2;
        vsts((vector_u8 &)reinterpret_22, (__ubuf__ uint8_t *)dst_s, 128, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_23 = (vector_u8 &)e3;
        vsts((vector_u8 &)reinterpret_23, (__ubuf__ uint8_t *)dst_s, 192, PK4_B32, pset_b8(PAT_ALL));
        vector_f32 &iv0_f = (vector_f32 &)iv0;
        vector_f32 &iv1_f = (vector_f32 &)iv1;
        vector_f32 &iv2_f = (vector_f32 &)iv2;
        vector_f32 &iv3_f = (vector_f32 &)iv3;
        vsts((vector_u32 &)iv0_f, (vector_u32 &)iv0_f, (__ubuf__ uint32_t *)inv_buf, 0, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv1_f, (vector_u32 &)iv1_f, (__ubuf__ uint32_t *)inv_buf, 128, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv2_f, (vector_u32 &)iv2_f, (__ubuf__ uint32_t *)inv_buf, 256, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv3_f, (vector_u32 &)iv3_f, (__ubuf__ uint32_t *)inv_buf, 384, INTLV_B32, pset_b8(PAT_ALL));
        mem_bar(VST_VLD);
        for (uint16_t p_1 = 0; p_1 < ceil_div; p_1 += 1) {
            const int32_t mul_6 = p_1 * 16;
            vector_f32 inv0;
            vlds(inv0, (__ubuf__ float *)(inv_buf + (mul_6)), 0, E2B_B32);
            const int32_t mul_7 = mul_6 + 8;
            vector_f32 inv1;
            vlds(inv1, (__ubuf__ float *)(inv_buf + (mul_7)), 0, E2B_B32);
            const int32_t mul_8 = p_1 * 128;
            vector_f32 load_4;
            vlds(load_4, (__ubuf__ float *)(g_f32 + (mul_8)), 0, NORM);
            vector_f32 ve0;
            vmul(ve0, load_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_5;
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8)), 0, NORM);
            vector_f32 vo0;
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_10 = mul_8 + 64;
            vector_f32 load_6;
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM);
            vector_f32 ve1;
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_7;
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_10)), 0, NORM);
            vector_f32 vo1;
            vmul(vo1, load_7, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f8e4m3 ce0;
            vcvt(ce0, ve0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
            vector_f8e4m3 co0;
            vcvt(co0, vo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
            vector_u8 &reinterpret_24 = (vector_u8 &)ce0;
            vector_u8 &reinterpret_25 = (vector_u8 &)co0;
            vector_u8 q0_u8;
            vor(q0_u8, reinterpret_24, reinterpret_25, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u16 &reinterpret_26 = (vector_u16 &)q0_u8;
            const int32_t mul_12 = p_1 * 256;
            vsts((vector_u16 &)reinterpret_26, (__ubuf__ uint16_t *)dst_q_u16, mul_12, PK_B32, pset_b8(PAT_ALL));
            vector_f8e4m3 ce1;
            vcvt(ce1, ve1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
            vector_f8e4m3 co1;
            vcvt(co1, vo1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
            vector_u8 &reinterpret_27 = (vector_u8 &)ce1;
            vector_u8 &reinterpret_28 = (vector_u8 &)co1;
            vector_u8 q1_u8;
            vor(q1_u8, reinterpret_27, reinterpret_28, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u16 &reinterpret_29 = (vector_u16 &)q1_u8;
            const int32_t mul_13 = mul_12 + 128;
            vsts((vector_u16 &)reinterpret_29, (__ubuf__ uint16_t *)dst_q_u16, mul_13, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp8_64_pair_half_1(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ float *g_f32, __ubuf__ float *u_f32, __ubuf__ float *cg_buf, __ubuf__ float *inv_buf,
    __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64);
        vector_bool m_vl8_f32 = pset_b32(PAT_VL8);
        const int32_t idiv_2 = rows + 1;
        const int32_t ceil_div = idiv_2 / 2;
        for (uint16_t p = 0; p < ceil_div; p += 1) {
            const int32_t off_b0 = p * 256;
            const int32_t off_b1 = off_b0 + 128;
            const int32_t off_f0 = p * 128;
            const int32_t off_f1 = off_f0 + 64;
            vector_bf16 load;
            vlds(load, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b0)), 0, NORM);
            vector_bf16 min_;
            vmins(min_, load, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g0;
            vmaxs(g0, min_, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_1;
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0)), 0, NORM);
            vector_bf16 min_1;
            vmins(min_1, load_1, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u0;
            vmaxs(u0, min_1, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_2;
            vlds(load_2, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b1)), 0, NORM);
            vector_bf16 min_2;
            vmins(min_2, load_2, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g1;
            vmaxs(g1, min_2, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_3;
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b1)), 0, NORM);
            vector_bf16 min_3;
            vmins(min_3, load_3, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u1;
            vmaxs(u1, min_3, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ge0;
            vcvt(ge0, g0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 go0;
            vcvt(go0, g0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ue0;
            vcvt(ue0, u0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 uo0;
            vcvt(uo0, u0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ge1;
            vcvt(ge1, g1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 go1;
            vcvt(go1, g1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 ue1;
            vcvt(ue1, u1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 uo1;
            vcvt(uo1, u1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vmadd(ue0, ge0, ge0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(uo0, go0, go0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(ue1, ge1, ge1, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(uo1, go1, go1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul;
            vmuls(mul, ge0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ee0;
            vexp(ee0, mul, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_1;
            vmuls(mul_1, go0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 eo0;
            vexp(eo0, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_2;
            vmuls(mul_2, ge1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ee1;
            vexp(ee1, mul_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 mul_3;
            vmuls(mul_3, go1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 eo1;
            vexp(eo1, mul_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add;
            vadds(add, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re0;
            vdiv(re0, ue0, add, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_1;
            vadds(add_1, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro0;
            vdiv(ro0, uo0, add_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_2;
            vadds(add_2, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re1;
            vdiv(re1, ue1, add_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_3;
            vadds(add_3, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro1;
            vdiv(ro1, uo1, add_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vector_f32 abs_;
            vabs(abs_, re0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_1;
            vabs(abs_1, ro0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_2;
            vmax(max_2, abs_, abs_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg0;
            vcgmax(cg0, max_2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_2;
            vabs(abs_2, re1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_3;
            vabs(abs_3, ro1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_3;
            vmax(max_3, abs_2, abs_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg1;
            vcgmax(cg1, max_3, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_4 = p * 16;
            vsts((vector_u32 &)cg0, (__ubuf__ uint32_t *)(cg_buf + (mul_4)), 0, NORM_B32, m_vl8_f32);
            vsts((vector_u32 &)cg1, (__ubuf__ uint32_t *)(cg_buf + (mul_4 + 8)), 0, NORM_B32, m_vl8_f32);
        }
        mem_bar(VST_VLD);
        vector_u32 c_254;
        vbr(c_254, (uint32_t)(254U));
        vector_f32 l0;
        vlds(l0, (__ubuf__ float *)cg_buf, 0, NORM);
        vector_f32 l1;
        vlds(l1, (__ubuf__ float *)(cg_buf + (64)), 0, NORM);
        vector_u32 &reinterpret = (vector_u32 &)l0;
        vector_u32 &reinterpret_1 = (vector_u32 &)l1;
        vector_u32 deinterleave;
        vector_u32 deinterleave_1;
        vdintlv((vector_u32 &)deinterleave, (vector_u32 &)deinterleave_1, (vector_u32 &)reinterpret,
            (vector_u32 &)reinterpret_1);
        vector_f32 l2;
        vlds(l2, (__ubuf__ float *)(cg_buf + (128)), 0, NORM);
        vector_f32 l3;
        vlds(l3, (__ubuf__ float *)(cg_buf + (192)), 0, NORM);
        vector_u32 &reinterpret_2 = (vector_u32 &)l2;
        vector_u32 &reinterpret_3 = (vector_u32 &)l3;
        vector_u32 deinterleave_2;
        vector_u32 deinterleave_3;
        vdintlv((vector_u32 &)deinterleave_2, (vector_u32 &)deinterleave_3, (vector_u32 &)reinterpret_2,
            (vector_u32 &)reinterpret_3);
        vector_f32 l4;
        vlds(l4, (__ubuf__ float *)(cg_buf + (256)), 0, NORM);
        vector_f32 l5;
        vlds(l5, (__ubuf__ float *)(cg_buf + (320)), 0, NORM);
        vector_u32 &reinterpret_4 = (vector_u32 &)l4;
        vector_u32 &reinterpret_5 = (vector_u32 &)l5;
        vector_u32 deinterleave_4;
        vector_u32 deinterleave_5;
        vdintlv((vector_u32 &)deinterleave_4, (vector_u32 &)deinterleave_5, (vector_u32 &)reinterpret_4,
            (vector_u32 &)reinterpret_5);
        vector_f32 l6;
        vlds(l6, (__ubuf__ float *)(cg_buf + (384)), 0, NORM);
        vector_f32 l7;
        vlds(l7, (__ubuf__ float *)(cg_buf + (448)), 0, NORM);
        vector_u32 &reinterpret_6 = (vector_u32 &)l6;
        vector_u32 &reinterpret_7 = (vector_u32 &)l7;
        vector_u32 deinterleave_6;
        vector_u32 deinterleave_7;
        vdintlv((vector_u32 &)deinterleave_6, (vector_u32 &)deinterleave_7, (vector_u32 &)reinterpret_6,
            (vector_u32 &)reinterpret_7);
        vector_f32 &reinterpret_8 = (vector_f32 &)deinterleave;
        vector_f32 &reinterpret_9 = (vector_f32 &)deinterleave_1;
        vector_f32 max_4;
        vmax(max_4, reinterpret_8, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm0;
        vmuls(vm0, max_4, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_10 = (vector_f32 &)deinterleave_2;
        vector_f32 &reinterpret_11 = (vector_f32 &)deinterleave_3;
        vector_f32 max_5;
        vmax(max_5, reinterpret_10, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm1;
        vmuls(vm1, max_5, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_12 = (vector_f32 &)deinterleave_4;
        vector_f32 &reinterpret_13 = (vector_f32 &)deinterleave_5;
        vector_f32 max_6;
        vmax(max_6, reinterpret_12, reinterpret_13, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm2;
        vmuls(vm2, max_6, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_14 = (vector_f32 &)deinterleave_6;
        vector_f32 &reinterpret_15 = (vector_f32 &)deinterleave_7;
        vector_f32 max_7;
        vmax(max_7, reinterpret_14, reinterpret_15, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm3;
        vmuls(vm3, max_7, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_16 = (vector_u32 &)vm0;
        vector_u32 add_5;
        vadds(add_5, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right;
        vshrs(shift_right, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_8;
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e0;
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1;
        vector_u32 add_6;
        vadds(add_6, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_1;
        vshrs(shift_right_1, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_9;
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e1;
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2;
        vector_u32 add_7;
        vadds(add_7, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_2;
        vshrs(shift_right_2, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_10;
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e2;
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3;
        vector_u32 add_8;
        vadds(add_8, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_3;
        vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_11;
        vmaxs(max_11, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e3;
        vmins(e3, max_11, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub;
        vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv0;
        vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_1;
        vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv1;
        vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_2;
        vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv2;
        vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 sub_3;
        vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 iv3;
        vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u8 &reinterpret_20 = (vector_u8 &)e0;
        vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)dst_s, 0, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_21 = (vector_u8 &)e1;
        vsts((vector_u8 &)reinterpret_21, (__ubuf__ uint8_t *)dst_s, 64, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_22 = (vector_u8 &)e2;
        vsts((vector_u8 &)reinterpret_22, (__ubuf__ uint8_t *)dst_s, 128, PK4_B32, pset_b8(PAT_ALL));
        vector_u8 &reinterpret_23 = (vector_u8 &)e3;
        vsts((vector_u8 &)reinterpret_23, (__ubuf__ uint8_t *)dst_s, 192, PK4_B32, pset_b8(PAT_ALL));
        vector_f32 &iv0_f = (vector_f32 &)iv0;
        vector_f32 &iv1_f = (vector_f32 &)iv1;
        vector_f32 &iv2_f = (vector_f32 &)iv2;
        vector_f32 &iv3_f = (vector_f32 &)iv3;
        vsts((vector_u32 &)iv0_f, (vector_u32 &)iv0_f, (__ubuf__ uint32_t *)inv_buf, 0, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv1_f, (vector_u32 &)iv1_f, (__ubuf__ uint32_t *)inv_buf, 128, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv2_f, (vector_u32 &)iv2_f, (__ubuf__ uint32_t *)inv_buf, 256, INTLV_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)iv3_f, (vector_u32 &)iv3_f, (__ubuf__ uint32_t *)inv_buf, 384, INTLV_B32, pset_b8(PAT_ALL));
        mem_bar(VST_VLD);
        for (uint16_t p_1 = 0; p_1 < ceil_div; p_1 += 1) {
            const int32_t mul_6 = p_1 * 16;
            vector_f32 inv0;
            vlds(inv0, (__ubuf__ float *)(inv_buf + (mul_6)), 0, E2B_B32);
            const int32_t mul_7 = mul_6 + 8;
            vector_f32 inv1;
            vlds(inv1, (__ubuf__ float *)(inv_buf + (mul_7)), 0, E2B_B32);
            const int32_t mul_8 = p_1 * 128;
            vector_f32 load_4;
            vlds(load_4, (__ubuf__ float *)(g_f32 + (mul_8)), 0, NORM);
            vector_f32 ve0;
            vmul(ve0, load_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_5;
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8)), 0, NORM);
            vector_f32 vo0;
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_10 = mul_8 + 64;
            vector_f32 load_6;
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM);
            vector_f32 ve1;
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_7;
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_10)), 0, NORM);
            vector_f32 vo1;
            vmul(vo1, load_7, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f8e4m3 ce0;
            vcvt(ce0, ve0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
            vector_f8e4m3 co0;
            vcvt(co0, vo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
            vector_u8 &reinterpret_24 = (vector_u8 &)ce0;
            vector_u8 &reinterpret_25 = (vector_u8 &)co0;
            vector_u8 q0_u8;
            vor(q0_u8, reinterpret_24, reinterpret_25, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u16 &reinterpret_26 = (vector_u16 &)q0_u8;
            const int32_t mul_12 = p_1 * 256;
            vsts((vector_u16 &)reinterpret_26, (__ubuf__ uint16_t *)dst_q_u16, mul_12 + 64, PK_B32, pset_b8(PAT_ALL));
            vector_f8e4m3 ce1;
            vcvt(ce1, ve1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
            vector_f8e4m3 co1;
            vcvt(co1, vo1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
            vector_u8 &reinterpret_27 = (vector_u8 &)ce1;
            vector_u8 &reinterpret_28 = (vector_u8 &)co1;
            vector_u8 q1_u8;
            vor(q1_u8, reinterpret_27, reinterpret_28, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u16 &reinterpret_29 = (vector_u16 &)q1_u8;
            vsts((vector_u16 &)reinterpret_29, (__ubuf__ uint16_t *)dst_q_u16, mul_12 + 192, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_zip_s4_to_s8(
    __ubuf__ uint32_t *s0_u32, __ubuf__ uint32_t *s1_u32, __ubuf__ uint32_t *dst_u32, int32_t n_rows) {
    __VEC_SCOPE__ {
        vector_u32 a0;
        vlds((vector_u32 &)a0, (__ubuf__ uint32_t *)s0_u32, 0, NORM);
        vector_u32 b0;
        vlds((vector_u32 &)b0, (__ubuf__ uint32_t *)s1_u32, 0, NORM);
        vsts((vector_u32 &)a0, (vector_u32 &)b0, (__ubuf__ uint32_t *)dst_u32, 0, INTLV_B32, pset_b8(PAT_ALL));
        if (n_rows > 64) {
            vector_u32 a1;
            vlds((vector_u32 &)a1, (__ubuf__ uint32_t *)s0_u32, 64, NORM);
            vector_u32 b1;
            vlds((vector_u32 &)b1, (__ubuf__ uint32_t *)s1_u32, 64, NORM);
            vsts((vector_u32 &)a1, (vector_u32 &)b1, (__ubuf__ uint32_t *)dst_u32, 128, INTLV_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mxfp8_256_1(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 48);
            vector_u16 c_7fff;
            vbr(c_7fff, (uint16_t)((uint16_t)(32767)));
            vector_u32 c_254;
            vbr(c_254, (uint32_t)(254U));
            vector_bool m_vl8_bf = pset_b16(PAT_ALL);
            uint32_t m_vl8_bf_count = 8U;
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE);
            vector_bool m_lo1 = pset_b32(PAT_VL1);
            vector_u32 arange;
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER);
            vector_u32 idx_div16;
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_align s_state;
            __ubuf__ uint8_t *s_cur = dst_s;
            for (uint16_t r = 0; r < rows; r += 1) {
                const int32_t in_off = r * 256;
                const int32_t out_off = r * 128;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off)), 0, NORM);
                vector_u16 &reinterpret = (vector_u16 &)x0;
                vector_u16 bitwise_and;
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax;
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg0 = (vector_bf16 &)cgmax;
                vector_f32 cast;
                vcvt(cast, cg0, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, cg0, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm0;
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul;
                vmuls(mul, vm0, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_1 = (vector_u32 &)mul;
                vector_u32 add;
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right;
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_1;
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e0;
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub;
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left;
                vshls(shift_left, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_2 = (vector_f32 &)shift_left;
                vector_f32 inv0;
                vselr((vector_u32 &)inv0, (vector_u32 &)reinterpret_2, (vector_u32 &)idx_div16);
                vector_f32 cast_2;
                vcvt(cast_2, x0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_1;
                vmul(mul_1, cast_2, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_3;
                vcvt(cast_3, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe0 = (vector_u8 &)cast_3;
                vector_f32 cast_4;
                vcvt(cast_4, x0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_2;
                vmul(mul_2, cast_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_5;
                vcvt(cast_5, mul_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo0 = (vector_u8 &)cast_5;
                vector_u8 bitwise_or;
                vor(bitwise_or, qe0, qo0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_3 = (vector_u16 &)bitwise_or;
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_q_u16, out_off, PK_B32, pset_b8(PAT_ALL));
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off + 128)), 0, NORM);
                vector_u16 &reinterpret_4 = (vector_u16 &)x1;
                vector_u16 bitwise_and_1;
                vand(bitwise_and_1, reinterpret_4, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_1;
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg1 = (vector_bf16 &)cgmax_1;
                vector_f32 cast_6;
                vcvt(cast_6, cg1, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, cg1, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm1;
                vmax(vm1, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_3;
                vmuls(mul_3, vm1, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_5 = (vector_u32 &)mul_3;
                vector_u32 add_2;
                vadds(add_2, reinterpret_5, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_1;
                vshrs(shift_right_1, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_2;
                vmaxs(max_2, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e1;
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_1;
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_1;
                vshls(shift_left_1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_6 = (vector_f32 &)shift_left_1;
                vector_f32 inv1;
                vselr((vector_u32 &)inv1, (vector_u32 &)reinterpret_6, (vector_u32 &)idx_div16);
                vector_f32 cast_8;
                vcvt(cast_8, x1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_4;
                vmul(mul_4, cast_8, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_9;
                vcvt(cast_9, mul_4, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe1 = (vector_u8 &)cast_9;
                vector_f32 cast_10;
                vcvt(cast_10, x1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_5;
                vmul(mul_5, cast_10, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_11;
                vcvt(cast_11, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo1 = (vector_u8 &)cast_11;
                vector_u8 bitwise_or_1;
                vor(bitwise_or_1, qe1, qo1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_7 = (vector_u16 &)bitwise_or_1;
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_q_u16, out_off + 64, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13;
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e8_u32;
                vsel(e8_u32, reinterpret_8, broadcast_13, m_lo1);
                vector_u8 &reinterpret_10 = (vector_u8 &)e8_u32;
                vstus(s_state, (uint32_t)(8), (vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
            }
            vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
        }
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx4_288(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 24);
            vector_u16 c_7fff;
            vbr(c_7fff, (uint16_t)((uint16_t)(32767)));
            vector_u32 c_254;
            vbr(c_254, (uint32_t)(254U));
            vector_bool m_vl8_bf = pset_b16(PAT_ALL);
            uint32_t m_vl8_bf_count = 8U;
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE);
            vector_bool m_lo1 = pset_b32(PAT_VL1);
            vector_bool m_lo2 = pset_b32(PAT_VL2);
            vector_bool m_lo3 = pset_b32(PAT_VL3);
            vector_bool m_32_u8 = pset_b8(PAT_ALL);
            uint32_t m_32_u8_count = 32U;
            m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
            vector_u32 arange;
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER);
            vector_u32 idx_div16;
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING);
            for (uint16_t r = 0; r < rows; r += 1) {
                const int32_t row_in = r * 512;
                const int32_t row_out = r * 288;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM);
                vector_u16 &reinterpret = (vector_u16 &)x0;
                vector_u16 bitwise_and;
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax;
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg0_bf = (vector_bf16 &)cgmax;
                vector_f32 cast;
                vcvt(cast, cg0_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, cg0_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm0;
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul;
                vmuls(mul, vm0, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_1 = (vector_u32 &)mul;
                vector_u32 add;
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right;
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_1;
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e0;
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub;
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv0_u32;
                vshls(inv0_u32, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_1;
                vshrs(shift_right_1, inv0_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or;
                vor(bitwise_or, inv0_u32, shift_right_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather;
                vselr((vector_u32 &)gather, (vector_u32 &)bitwise_or, (vector_u32 &)idx_div16);
                vector_bf16 &inv0_bf = (vector_bf16 &)gather;
                vector_bf16 mul_1;
                vmul(mul_1, x0, inv0_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q0_fp4;
                vcvt(q0_fp4, mul_1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_2 = (vector_u8 &)q0_fp4;
                vsts((vector_u8 &)reinterpret_2, (__ubuf__ uint8_t *)dst_mx_u8, row_out, PK4_B32, pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM);
                vector_u16 &reinterpret_3 = (vector_u16 &)x1;
                vector_u16 bitwise_and_1;
                vand(bitwise_and_1, reinterpret_3, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_1;
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg1_bf = (vector_bf16 &)cgmax_1;
                vector_f32 cast_2;
                vcvt(cast_2, cg1_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_3;
                vcvt(cast_3, cg1_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm1;
                vmax(vm1, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_2;
                vmuls(mul_2, vm1, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_4 = (vector_u32 &)mul_2;
                vector_u32 add_2;
                vadds(add_2, reinterpret_4, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_2;
                vshrs(shift_right_2, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_2;
                vmaxs(max_2, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e1;
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_1;
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv1_u32;
                vshls(inv1_u32, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_3;
                vshrs(shift_right_3, inv1_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_1;
                vor(bitwise_or_1, inv1_u32, shift_right_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_1;
                vselr((vector_u32 &)gather_1, (vector_u32 &)bitwise_or_1, (vector_u32 &)idx_div16);
                vector_bf16 &inv1_bf = (vector_bf16 &)gather_1;
                vector_bf16 mul_3;
                vmul(mul_3, x1, inv1_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q1_fp4;
                vcvt(q1_fp4, mul_3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_5 = (vector_u8 &)q1_fp4;
                vsts(
                    (vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 64, PK4_B32, pset_b8(PAT_ALL));
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_6 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_7 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_15;
                vdup(broadcast_15, reinterpret_7, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e01_u32;
                vsel(e01_u32, reinterpret_6, broadcast_15, m_lo1);
                vector_bf16 x2;
                vlds(x2, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 256)), 0, NORM);
                vector_u16 &reinterpret_8 = (vector_u16 &)x2;
                vector_u16 bitwise_and_2;
                vand(bitwise_and_2, reinterpret_8, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_2;
                vcgmax(cgmax_2, bitwise_and_2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg2_bf = (vector_bf16 &)cgmax_2;
                vector_f32 cast_4;
                vcvt(cast_4, cg2_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_5;
                vcvt(cast_5, cg2_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm2;
                vmax(vm2, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_4;
                vmuls(mul_4, vm2, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_9 = (vector_u32 &)mul_4;
                vector_u32 add_5;
                vadds(add_5, reinterpret_9, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_4;
                vshrs(shift_right_4, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_3;
                vmaxs(max_3, shift_right_4, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e2;
                vmins(e2, max_3, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_2;
                vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv2_u32;
                vshls(inv2_u32, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_5;
                vshrs(shift_right_5, inv2_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_2;
                vor(bitwise_or_2, inv2_u32, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_2;
                vselr((vector_u32 &)gather_2, (vector_u32 &)bitwise_or_2, (vector_u32 &)idx_div16);
                vector_bf16 &inv2_bf = (vector_bf16 &)gather_2;
                vector_bf16 mul_5;
                vmul(mul_5, x2, inv2_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q2_fp4;
                vcvt(q2_fp4, mul_5, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_10 = (vector_u8 &)q2_fp4;
                vsts((vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 128, PK4_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_2;
                vpack(pack_2, e2, LOWER);
                vector_u8 e2_u8;
                vpack(e2_u8, pack_2, LOWER);
                vector_u32 &reinterpret_11 = (vector_u32 &)e2_u8;
                vector_u32 broadcast_23;
                vdup(broadcast_23, reinterpret_11, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e012_u32;
                vsel(e012_u32, e01_u32, broadcast_23, m_lo2);
                vector_bf16 x3;
                vlds(x3, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 384)), 0, NORM);
                vector_u16 &reinterpret_12 = (vector_u16 &)x3;
                vector_u16 bitwise_and_3;
                vand(bitwise_and_3, reinterpret_12, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_3;
                vcgmax(cgmax_3, bitwise_and_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg3_bf = (vector_bf16 &)cgmax_3;
                vector_f32 cast_6;
                vcvt(cast_6, cg3_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, cg3_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm3;
                vmax(vm3, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_6;
                vmuls(mul_6, vm3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_13 = (vector_u32 &)mul_6;
                vector_u32 add_8;
                vadds(add_8, reinterpret_13, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_6;
                vshrs(shift_right_6, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_4;
                vmaxs(max_4, shift_right_6, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e3;
                vmins(e3, max_4, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_3;
                vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv3_u32;
                vshls(inv3_u32, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_7;
                vshrs(shift_right_7, inv3_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_3;
                vor(bitwise_or_3, inv3_u32, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_3;
                vselr((vector_u32 &)gather_3, (vector_u32 &)bitwise_or_3, (vector_u32 &)idx_div16);
                vector_bf16 &inv3_bf = (vector_bf16 &)gather_3;
                vector_bf16 mul_7;
                vmul(mul_7, x3, inv3_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q3_fp4;
                vcvt(q3_fp4, mul_7, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_14 = (vector_u8 &)q3_fp4;
                vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 192, PK4_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_3;
                vpack(pack_3, e3, LOWER);
                vector_u8 e3_u8;
                vpack(e3_u8, pack_3, LOWER);
                vector_u32 &reinterpret_15 = (vector_u32 &)e3_u8;
                vector_u32 broadcast_31;
                vdup(broadcast_31, reinterpret_15, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e16_u32;
                vsel(e16_u32, e012_u32, broadcast_31, m_lo3);
                vector_u8 &reinterpret_16 = (vector_u8 &)e16_u32;
                vsts((vector_u8 &)reinterpret_16, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out + 256)), 0, NORM_B8,
                    m_32_u8);
            }
        }
    }
}

__aicore__ inline void vf_mx_zero_i32_1(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z;
        vbr(z, (int32_t)(0));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx4_288_1(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 24);
            vector_u16 c_7fff;
            vbr(c_7fff, (uint16_t)((uint16_t)(32767)));
            vector_u32 c_254;
            vbr(c_254, (uint32_t)(254U));
            vector_bool m_vl8_bf = pset_b16(PAT_ALL);
            uint32_t m_vl8_bf_count = 8U;
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE);
            vector_bool m_lo1 = pset_b32(PAT_VL1);
            vector_bool m_lo2 = pset_b32(PAT_VL2);
            vector_bool m_lo3 = pset_b32(PAT_VL3);
            vector_bool m_32_u8 = pset_b8(PAT_ALL);
            uint32_t m_32_u8_count = 32U;
            m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
            vector_u32 arange;
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER);
            vector_u32 idx_div16;
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING);
            for (uint16_t r = 0; r < rows; r += 1) {
                const int32_t row_in = r * 512;
                const int32_t row_out = r * 288;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM);
                vector_u16 &reinterpret = (vector_u16 &)x0;
                vector_u16 bitwise_and;
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax;
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg0_bf = (vector_bf16 &)cgmax;
                vector_f32 cast;
                vcvt(cast, cg0_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, cg0_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm0;
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul;
                vmuls(mul, vm0, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_1 = (vector_u32 &)mul;
                vector_u32 add;
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right;
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_1;
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e0;
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub;
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv0_u32;
                vshls(inv0_u32, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_1;
                vshrs(shift_right_1, inv0_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or;
                vor(bitwise_or, inv0_u32, shift_right_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather;
                vselr((vector_u32 &)gather, (vector_u32 &)bitwise_or, (vector_u32 &)idx_div16);
                vector_bf16 &inv0_bf = (vector_bf16 &)gather;
                vector_bf16 mul_1;
                vmul(mul_1, x0, inv0_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q0_fp4;
                vcvt(q0_fp4, mul_1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_2 = (vector_u8 &)q0_fp4;
                vsts((vector_u8 &)reinterpret_2, (__ubuf__ uint8_t *)dst_mx_u8, row_out, PK4_B32, pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM);
                vector_u16 &reinterpret_3 = (vector_u16 &)x1;
                vector_u16 bitwise_and_1;
                vand(bitwise_and_1, reinterpret_3, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_1;
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg1_bf = (vector_bf16 &)cgmax_1;
                vector_f32 cast_2;
                vcvt(cast_2, cg1_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_3;
                vcvt(cast_3, cg1_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm1;
                vmax(vm1, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_2;
                vmuls(mul_2, vm1, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_4 = (vector_u32 &)mul_2;
                vector_u32 add_2;
                vadds(add_2, reinterpret_4, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_2;
                vshrs(shift_right_2, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_2;
                vmaxs(max_2, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e1;
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_1;
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv1_u32;
                vshls(inv1_u32, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_3;
                vshrs(shift_right_3, inv1_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_1;
                vor(bitwise_or_1, inv1_u32, shift_right_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_1;
                vselr((vector_u32 &)gather_1, (vector_u32 &)bitwise_or_1, (vector_u32 &)idx_div16);
                vector_bf16 &inv1_bf = (vector_bf16 &)gather_1;
                vector_bf16 mul_3;
                vmul(mul_3, x1, inv1_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q1_fp4;
                vcvt(q1_fp4, mul_3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_5 = (vector_u8 &)q1_fp4;
                vsts(
                    (vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 64, PK4_B32, pset_b8(PAT_ALL));
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_6 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_7 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_15;
                vdup(broadcast_15, reinterpret_7, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e01_u32;
                vsel(e01_u32, reinterpret_6, broadcast_15, m_lo1);
                vector_bf16 x2;
                vlds(x2, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 256)), 0, NORM);
                vector_u16 &reinterpret_8 = (vector_u16 &)x2;
                vector_u16 bitwise_and_2;
                vand(bitwise_and_2, reinterpret_8, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_2;
                vcgmax(cgmax_2, bitwise_and_2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg2_bf = (vector_bf16 &)cgmax_2;
                vector_f32 cast_4;
                vcvt(cast_4, cg2_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_5;
                vcvt(cast_5, cg2_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm2;
                vmax(vm2, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_4;
                vmuls(mul_4, vm2, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_9 = (vector_u32 &)mul_4;
                vector_u32 add_5;
                vadds(add_5, reinterpret_9, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_4;
                vshrs(shift_right_4, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_3;
                vmaxs(max_3, shift_right_4, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e2;
                vmins(e2, max_3, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_2;
                vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv2_u32;
                vshls(inv2_u32, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_5;
                vshrs(shift_right_5, inv2_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_2;
                vor(bitwise_or_2, inv2_u32, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_2;
                vselr((vector_u32 &)gather_2, (vector_u32 &)bitwise_or_2, (vector_u32 &)idx_div16);
                vector_bf16 &inv2_bf = (vector_bf16 &)gather_2;
                vector_bf16 mul_5;
                vmul(mul_5, x2, inv2_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q2_fp4;
                vcvt(q2_fp4, mul_5, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_10 = (vector_u8 &)q2_fp4;
                vsts((vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 128, PK4_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_2;
                vpack(pack_2, e2, LOWER);
                vector_u8 e2_u8;
                vpack(e2_u8, pack_2, LOWER);
                vector_u32 &reinterpret_11 = (vector_u32 &)e2_u8;
                vector_u32 broadcast_23;
                vdup(broadcast_23, reinterpret_11, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e012_u32;
                vsel(e012_u32, e01_u32, broadcast_23, m_lo2);
                vector_bf16 x3;
                vlds(x3, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 384)), 0, NORM);
                vector_u16 &reinterpret_12 = (vector_u16 &)x3;
                vector_u16 bitwise_and_3;
                vand(bitwise_and_3, reinterpret_12, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_3;
                vcgmax(cgmax_3, bitwise_and_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg3_bf = (vector_bf16 &)cgmax_3;
                vector_f32 cast_6;
                vcvt(cast_6, cg3_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, cg3_bf, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm3;
                vmax(vm3, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_6;
                vmuls(mul_6, vm3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_13 = (vector_u32 &)mul_6;
                vector_u32 add_8;
                vadds(add_8, reinterpret_13, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_6;
                vshrs(shift_right_6, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_4;
                vmaxs(max_4, shift_right_6, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e3;
                vmins(e3, max_4, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_3;
                vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 inv3_u32;
                vshls(inv3_u32, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_7;
                vshrs(shift_right_7, inv3_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 bitwise_or_3;
                vor(bitwise_or_3, inv3_u32, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 gather_3;
                vselr((vector_u32 &)gather_3, (vector_u32 &)bitwise_or_3, (vector_u32 &)idx_div16);
                vector_bf16 &inv3_bf = (vector_bf16 &)gather_3;
                vector_bf16 mul_7;
                vmul(mul_7, x3, inv3_bf, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f4e2m1x2 q3_fp4;
                vcvt(q3_fp4, mul_7, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
                vector_u8 &reinterpret_14 = (vector_u8 &)q3_fp4;
                vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 192, PK4_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_3;
                vpack(pack_3, e3, LOWER);
                vector_u8 e3_u8;
                vpack(e3_u8, pack_3, LOWER);
                vector_u32 &reinterpret_15 = (vector_u32 &)e3_u8;
                vector_u32 broadcast_31;
                vdup(broadcast_31, reinterpret_15, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e16_u32;
                vsel(e16_u32, e012_u32, broadcast_31, m_lo3);
                vector_u8 &reinterpret_16 = (vector_u8 &)e16_u32;
                vsts((vector_u8 &)reinterpret_16, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out + 256)), 0, NORM_B8,
                    m_32_u8);
            }
        }
    }
}

__aicore__ inline void vf_mx_split_mx4_288(
    __ubuf__ uint8_t *src_mx_u8, __ubuf__ uint8_t *dst_q_u8, __ubuf__ uint8_t *dst_s_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        vector_bool m_32_u8 = pset_b8(PAT_ALL);
        uint32_t m_32_u8_count = 32U;
        m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
        vector_align s_state;
        __ubuf__ uint8_t *s_cur = dst_s_u8;
        for (uint16_t r = 0; r < n_rows; r += 1) {
            const int32_t mul = r * 288;
            vector_u8 q;
            vlds((vector_u8 &)q, (__ubuf__ uint8_t *)src_mx_u8, mul, NORM);
            vsts((vector_u8 &)q, (__ubuf__ uint8_t *)(dst_q_u8 + (r * 256)), 0, NORM_B8, pset_b8(PAT_ALL));
            vector_u8 s;
            vlds((vector_u8 &)s, (__ubuf__ uint8_t *)src_mx_u8, mul + 256, NORM);
            vand((vector_u8 &)s, (vector_u8 &)s, (vector_u8 &)s, m_32_u8, MODE_ZEROING);
            vstus(s_state, (uint32_t)(16), (vector_u8 &)s, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
        }
        vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
    }
}

__aicore__ inline void vf_mx_split_mx4_288_1(
    __ubuf__ uint8_t *src_mx_u8, __ubuf__ uint8_t *dst_q_u8, __ubuf__ uint8_t *dst_s_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64);
        vector_bool m_32_u8 = pset_b8(PAT_ALL);
        uint32_t m_32_u8_count = 32U;
        m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
        vector_align s_state;
        __ubuf__ uint8_t *s_cur = dst_s_u8;
        for (uint16_t r = 0; r < rows; r += 1) {
            const int32_t mul = r * 288;
            vector_u8 q;
            vlds((vector_u8 &)q, (__ubuf__ uint8_t *)src_mx_u8, mul, NORM);
            vsts((vector_u8 &)q, (__ubuf__ uint8_t *)(dst_q_u8 + (r * 256)), 0, NORM_B8, pset_b8(PAT_ALL));
            vector_u8 s;
            vlds((vector_u8 &)s, (__ubuf__ uint8_t *)src_mx_u8, mul + 256, NORM);
            vand((vector_u8 &)s, (vector_u8 &)s, (vector_u8 &)s, m_32_u8, MODE_ZEROING);
            vstus(s_state, (uint32_t)(16), (vector_u8 &)s, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
        }
        vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp4_128_f16_2r(__ubuf__ half *g_f16, __ubuf__ half *u_f16,
    __ubuf__ bfloat16_t *h_bf16, __ubuf__ half *cg_buf_f16, __ubuf__ uint32_t *inv_buf, __ubuf__ uint8_t *dst_q_half,
    __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 128);
        vector_align st_state;
        __ubuf__ half *cg_cur = cg_buf_f16;
        const int32_t idiv_43 = rows + 1;
        const int32_t ceil_div = idiv_43 / 2;
        for (uint16_t p = 0; p < ceil_div; p += 1) {
            const int32_t o0 = p * 256;
            const int32_t o1 = o0 + 128;
            vector_f16 load;
            vlds(load, (__ubuf__ half *)(g_f16 + (o0)), 0, NORM);
            vector_f16 min_;
            vmins(min_, load, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 g0;
            vmaxs(g0, min_, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_1;
            vlds(load_1, (__ubuf__ half *)(u_f16 + (o0)), 0, NORM);
            vector_f16 min_1;
            vmins(min_1, load_1, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 u0;
            vmaxs(u0, min_1, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_2;
            vlds(load_2, (__ubuf__ half *)(g_f16 + (o1)), 0, NORM);
            vector_f16 min_2;
            vmins(min_2, load_2, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 g1;
            vmaxs(g1, min_2, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_3;
            vlds(load_3, (__ubuf__ half *)(u_f16 + (o1)), 0, NORM);
            vector_f16 min_3;
            vmins(min_3, load_3, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 u1;
            vmaxs(u1, min_3, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(u0, g0, g0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(u1, g1, g1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 mul;
            vmuls(mul, g0, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 e0;
            vexp(e0, mul, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 mul_1;
            vmuls(mul_1, g1, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 e1;
            vexp(e1, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 add;
            vadds(add, e0, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 r0;
            vdiv(r0, u0, add, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 add_1;
            vadds(add_1, e1, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 r1;
            vdiv(r1, u1, add_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 cast;
            vcvt(cast, r0, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING);
            vsts((vector_u16 &)cast, (__ubuf__ uint16_t *)(h_bf16 + (o0)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 cast_1;
            vcvt(cast_1, r1, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING);
            vsts((vector_u16 &)cast_1, (__ubuf__ uint16_t *)(h_bf16 + (o1)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_f16 abs_;
            vabs(abs_, r0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 c0;
            vcgmax(c0, abs_, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 abs_1;
            vabs(abs_1, r1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 c1;
            vcgmax(c1, abs_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c0, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE);
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c1, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE);
        }
        vstas(st_state, (__ubuf__ uint16_t *&)cg_cur, (int32_t)(0), POST_UPDATE);
        mem_bar(VST_VLD);
        vector_u32 c_254;
        vbr(c_254, (uint32_t)(254U));
        const int32_t idiv_44 = rows + 63;
        const int32_t ceil_div_1 = idiv_44 / 64;
        for (uint16_t h2 = 0; h2 < ceil_div_1; h2 += 1) {
            const int32_t co = h2 * 512;
            const int32_t so0 = h2 * 256;
            const int32_t so1 = so0 + 64;
            const int32_t so2 = so0 + 128;
            const int32_t so3 = so0 + 192;
            vector_f16 l0;
            vlds(l0, (__ubuf__ half *)(cg_buf_f16 + (co)), 0, NORM);
            const int32_t add_3 = co + 128;
            vector_f16 l1;
            vlds(l1, (__ubuf__ half *)(cg_buf_f16 + (add_3)), 0, NORM);
            const int32_t add_4 = co + 256;
            vector_f16 l2;
            vlds(l2, (__ubuf__ half *)(cg_buf_f16 + (add_4)), 0, NORM);
            const int32_t add_5 = co + 384;
            vector_f16 l3;
            vlds(l3, (__ubuf__ half *)(cg_buf_f16 + (add_5)), 0, NORM);
            vector_f32 cast_2;
            vcvt(cast_2, l0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_3;
            vcvt(cast_3, l0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_3;
            vmax(max_3, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm0;
            vmuls(vm0, max_3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_4;
            vcvt(cast_4, l1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_5;
            vcvt(cast_5, l1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_4;
            vmax(max_4, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm1;
            vmuls(vm1, max_4, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_6;
            vcvt(cast_6, l2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_7;
            vcvt(cast_7, l2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_5;
            vmax(max_5, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm2;
            vmuls(vm2, max_5, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_8;
            vcvt(cast_8, l3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_9;
            vcvt(cast_9, l3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_6;
            vmax(max_6, cast_8, cast_9, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm3;
            vmuls(vm3, max_6, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret = (vector_u32 &)vm0;
            vector_u32 add_6;
            vadds(add_6, reinterpret, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right;
            vshrs(shift_right, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_7;
            vmaxs(max_7, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e0_1;
            vmins(e0_1, max_7, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_1 = (vector_u32 &)vm1;
            vector_u32 add_7;
            vadds(add_7, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_1;
            vshrs(shift_right_1, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_8;
            vmaxs(max_8, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e1_1;
            vmins(e1_1, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_2 = (vector_u32 &)vm2;
            vector_u32 add_8;
            vadds(add_8, reinterpret_2, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_2;
            vshrs(shift_right_2, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_9;
            vmaxs(max_9, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e2;
            vmins(e2, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_3 = (vector_u32 &)vm3;
            vector_u32 add_9;
            vadds(add_9, reinterpret_3, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_3;
            vshrs(shift_right_3, add_9, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_10;
            vmaxs(max_10, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e3;
            vmins(e3, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub;
            vsub(sub, c_254, e0_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv0;
            vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_1;
            vsub(sub_1, c_254, e1_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv1;
            vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_2;
            vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv2;
            vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_3;
            vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv3;
            vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u8 &reinterpret_4 = (vector_u8 &)e0_1;
            vsts((vector_u8 &)reinterpret_4, (__ubuf__ uint8_t *)dst_s, so0, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_5 = (vector_u8 &)e1_1;
            vsts((vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_s, so1, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_6 = (vector_u8 &)e2;
            vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)dst_s, so2, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_7 = (vector_u8 &)e3;
            vsts((vector_u8 &)reinterpret_7, (__ubuf__ uint8_t *)dst_s, so3, PK4_B32, pset_b8(PAT_ALL));
            vector_u32 shift_right_4;
            vshrs(shift_right_4, iv0, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv0_p;
            vor(iv0_p, iv0, shift_right_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_5;
            vshrs(shift_right_5, iv1, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv1_p;
            vor(iv1_p, iv1, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_6;
            vshrs(shift_right_6, iv2, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv2_p;
            vor(iv2_p, iv2, shift_right_6, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_7;
            vshrs(shift_right_7, iv3, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv3_p;
            vor(iv3_p, iv3, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)iv0_p, (vector_u32 &)iv0_p, (__ubuf__ uint32_t *)inv_buf, co, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv1_p, (vector_u32 &)iv1_p, (__ubuf__ uint32_t *)inv_buf, add_3, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv2_p, (vector_u32 &)iv2_p, (__ubuf__ uint32_t *)inv_buf, add_4, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv3_p, (vector_u32 &)iv3_p, (__ubuf__ uint32_t *)inv_buf, add_5, INTLV_B32,
                pset_b8(PAT_ALL));
        }
        mem_bar(VST_VLD);
        const int32_t idiv_45 = rows + 3;
        const int32_t ceil_div_2 = idiv_45 / 4;
        for (uint16_t q = 0; q < ceil_div_2; q += 1) {
            const int32_t mul_6 = q * 512;
            vector_bf16 y0_;
            vlds(y0_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_6)), 0, NORM);
            const int32_t mul_7 = q * 32;
            vector_u32 s0;
            vlds((vector_u32 &)s0, (__ubuf__ uint32_t *)(inv_buf + (mul_7)), 0, E2B_B32);
            const int32_t mul_8 = mul_6 + 128;
            vector_bf16 y1_;
            vlds(y1_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_8)), 0, NORM);
            const int32_t mul_9 = mul_7 + 8;
            vector_u32 s1;
            vlds((vector_u32 &)s1, (__ubuf__ uint32_t *)(inv_buf + (mul_9)), 0, E2B_B32);
            const int32_t mul_10 = mul_6 + 256;
            vector_bf16 y2;
            vlds(y2, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_10)), 0, NORM);
            const int32_t mul_11 = mul_7 + 16;
            vector_u32 s2;
            vlds((vector_u32 &)s2, (__ubuf__ uint32_t *)(inv_buf + (mul_11)), 0, E2B_B32);
            const int32_t mul_12 = mul_6 + 384;
            vector_bf16 y3;
            vlds(y3, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_12)), 0, NORM);
            const int32_t mul_13 = mul_7 + 24;
            vector_u32 s3;
            vlds((vector_u32 &)s3, (__ubuf__ uint32_t *)(inv_buf + (mul_13)), 0, E2B_B32);
            vector_bf16 &reinterpret_8 = (vector_bf16 &)s0;
            vector_bf16 x0;
            vmul(x0, y0_, reinterpret_8, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_9 = (vector_bf16 &)s1;
            vector_bf16 x1;
            vmul(x1, y1_, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_10 = (vector_bf16 &)s2;
            vector_bf16 x2;
            vmul(x2, y2, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_11 = (vector_bf16 &)s3;
            vector_bf16 x3;
            vmul(x3, y3, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f4e2m1x2 fp0;
            vcvt(fp0, x0, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp1;
            vcvt(fp1, x1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp2;
            vcvt(fp2, x2, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp3;
            vcvt(fp3, x3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_u8 &reinterpret_12 = (vector_u8 &)fp0;
            vsts((vector_u8 &)reinterpret_12, (__ubuf__ uint8_t *)dst_q_half, mul_6, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_13 = (vector_u8 &)fp1;
            vsts((vector_u8 &)reinterpret_13, (__ubuf__ uint8_t *)dst_q_half, mul_8, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_14 = (vector_u8 &)fp2;
            vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_q_half, mul_10, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_15 = (vector_u8 &)fp3;
            vsts((vector_u8 &)reinterpret_15, (__ubuf__ uint8_t *)dst_q_half, mul_12, PK4_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp4_128_f16_2r_1(__ubuf__ half *g_f16, __ubuf__ half *u_f16,
    __ubuf__ bfloat16_t *h_bf16, __ubuf__ half *cg_buf_f16, __ubuf__ uint32_t *inv_buf, __ubuf__ uint8_t *dst_q_half,
    __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 128);
        vector_align st_state;
        __ubuf__ half *cg_cur = cg_buf_f16;
        const int32_t idiv_46 = rows + 1;
        const int32_t ceil_div = idiv_46 / 2;
        for (uint16_t p = 0; p < ceil_div; p += 1) {
            const int32_t o0 = p * 256;
            const int32_t o1 = o0 + 128;
            vector_f16 load;
            vlds(load, (__ubuf__ half *)(g_f16 + (o0)), 0, NORM);
            vector_f16 min_;
            vmins(min_, load, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 g0;
            vmaxs(g0, min_, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_1;
            vlds(load_1, (__ubuf__ half *)(u_f16 + (o0)), 0, NORM);
            vector_f16 min_1;
            vmins(min_1, load_1, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 u0;
            vmaxs(u0, min_1, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_2;
            vlds(load_2, (__ubuf__ half *)(g_f16 + (o1)), 0, NORM);
            vector_f16 min_2;
            vmins(min_2, load_2, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 g1;
            vmaxs(g1, min_2, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 load_3;
            vlds(load_3, (__ubuf__ half *)(u_f16 + (o1)), 0, NORM);
            vector_f16 min_3;
            vmins(min_3, load_3, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 u1;
            vmaxs(u1, min_3, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(u0, g0, g0, pset_b8(PAT_ALL), MODE_ZEROING);
            vmadd(u1, g1, g1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 mul;
            vmuls(mul, g0, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 e0;
            vexp(e0, mul, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 mul_1;
            vmuls(mul_1, g1, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 e1;
            vexp(e1, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 add;
            vadds(add, e0, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 r0;
            vdiv(r0, u0, add, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 add_1;
            vadds(add_1, e1, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 r1;
            vdiv(r1, u1, add_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 cast;
            vcvt(cast, r0, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING);
            vsts((vector_u16 &)cast, (__ubuf__ uint16_t *)(h_bf16 + (o0)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 cast_1;
            vcvt(cast_1, r1, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING);
            vsts((vector_u16 &)cast_1, (__ubuf__ uint16_t *)(h_bf16 + (o1)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_f16 abs_;
            vabs(abs_, r0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 c0;
            vcgmax(c0, abs_, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 abs_1;
            vabs(abs_1, r1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f16 c1;
            vcgmax(c1, abs_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c0, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE);
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c1, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE);
        }
        vstas(st_state, (__ubuf__ uint16_t *&)cg_cur, (int32_t)(0), POST_UPDATE);
        mem_bar(VST_VLD);
        vector_u32 c_254;
        vbr(c_254, (uint32_t)(254U));
        const int32_t idiv_47 = rows + 63;
        const int32_t ceil_div_1 = idiv_47 / 64;
        for (uint16_t h2 = 0; h2 < ceil_div_1; h2 += 1) {
            const int32_t co = h2 * 512;
            const int32_t so0 = h2 * 256;
            const int32_t so1 = so0 + 64;
            const int32_t so2 = so0 + 128;
            const int32_t so3 = so0 + 192;
            vector_f16 l0;
            vlds(l0, (__ubuf__ half *)(cg_buf_f16 + (co)), 0, NORM);
            const int32_t add_3 = co + 128;
            vector_f16 l1;
            vlds(l1, (__ubuf__ half *)(cg_buf_f16 + (add_3)), 0, NORM);
            const int32_t add_4 = co + 256;
            vector_f16 l2;
            vlds(l2, (__ubuf__ half *)(cg_buf_f16 + (add_4)), 0, NORM);
            const int32_t add_5 = co + 384;
            vector_f16 l3;
            vlds(l3, (__ubuf__ half *)(cg_buf_f16 + (add_5)), 0, NORM);
            vector_f32 cast_2;
            vcvt(cast_2, l0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_3;
            vcvt(cast_3, l0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_3;
            vmax(max_3, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm0;
            vmuls(vm0, max_3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_4;
            vcvt(cast_4, l1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_5;
            vcvt(cast_5, l1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_4;
            vmax(max_4, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm1;
            vmuls(vm1, max_4, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_6;
            vcvt(cast_6, l2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_7;
            vcvt(cast_7, l2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_5;
            vmax(max_5, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm2;
            vmuls(vm2, max_5, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cast_8;
            vcvt(cast_8, l3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 cast_9;
            vcvt(cast_9, l3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
            vector_f32 max_6;
            vmax(max_6, cast_8, cast_9, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 vm3;
            vmuls(vm3, max_6, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret = (vector_u32 &)vm0;
            vector_u32 add_6;
            vadds(add_6, reinterpret, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right;
            vshrs(shift_right, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_7;
            vmaxs(max_7, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e0_1;
            vmins(e0_1, max_7, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_1 = (vector_u32 &)vm1;
            vector_u32 add_7;
            vadds(add_7, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_1;
            vshrs(shift_right_1, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_8;
            vmaxs(max_8, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e1_1;
            vmins(e1_1, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_2 = (vector_u32 &)vm2;
            vector_u32 add_8;
            vadds(add_8, reinterpret_2, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_2;
            vshrs(shift_right_2, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_9;
            vmaxs(max_9, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e2;
            vmins(e2, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 &reinterpret_3 = (vector_u32 &)vm3;
            vector_u32 add_9;
            vadds(add_9, reinterpret_3, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_3;
            vshrs(shift_right_3, add_9, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 max_10;
            vmaxs(max_10, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 e3;
            vmins(e3, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub;
            vsub(sub, c_254, e0_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv0;
            vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_1;
            vsub(sub_1, c_254, e1_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv1;
            vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_2;
            vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv2;
            vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 sub_3;
            vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv3;
            vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u8 &reinterpret_4 = (vector_u8 &)e0_1;
            vsts((vector_u8 &)reinterpret_4, (__ubuf__ uint8_t *)dst_s, so0, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_5 = (vector_u8 &)e1_1;
            vsts((vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_s, so1, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_6 = (vector_u8 &)e2;
            vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)dst_s, so2, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_7 = (vector_u8 &)e3;
            vsts((vector_u8 &)reinterpret_7, (__ubuf__ uint8_t *)dst_s, so3, PK4_B32, pset_b8(PAT_ALL));
            vector_u32 shift_right_4;
            vshrs(shift_right_4, iv0, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv0_p;
            vor(iv0_p, iv0, shift_right_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_5;
            vshrs(shift_right_5, iv1, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv1_p;
            vor(iv1_p, iv1, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_6;
            vshrs(shift_right_6, iv2, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv2_p;
            vor(iv2_p, iv2, shift_right_6, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 shift_right_7;
            vshrs(shift_right_7, iv3, 16, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_u32 iv3_p;
            vor(iv3_p, iv3, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)iv0_p, (vector_u32 &)iv0_p, (__ubuf__ uint32_t *)inv_buf, co, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv1_p, (vector_u32 &)iv1_p, (__ubuf__ uint32_t *)inv_buf, add_3, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv2_p, (vector_u32 &)iv2_p, (__ubuf__ uint32_t *)inv_buf, add_4, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)iv3_p, (vector_u32 &)iv3_p, (__ubuf__ uint32_t *)inv_buf, add_5, INTLV_B32,
                pset_b8(PAT_ALL));
        }
        mem_bar(VST_VLD);
        const int32_t idiv_48 = rows + 3;
        const int32_t ceil_div_2 = idiv_48 / 4;
        for (uint16_t q = 0; q < ceil_div_2; q += 1) {
            const int32_t mul_6 = q * 512;
            vector_bf16 y0_;
            vlds(y0_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_6)), 0, NORM);
            const int32_t mul_7 = q * 32;
            vector_u32 s0;
            vlds((vector_u32 &)s0, (__ubuf__ uint32_t *)(inv_buf + (mul_7)), 0, E2B_B32);
            const int32_t mul_8 = mul_6 + 128;
            vector_bf16 y1_;
            vlds(y1_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_8)), 0, NORM);
            const int32_t mul_9 = mul_7 + 8;
            vector_u32 s1;
            vlds((vector_u32 &)s1, (__ubuf__ uint32_t *)(inv_buf + (mul_9)), 0, E2B_B32);
            const int32_t mul_10 = mul_6 + 256;
            vector_bf16 y2;
            vlds(y2, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_10)), 0, NORM);
            const int32_t mul_11 = mul_7 + 16;
            vector_u32 s2;
            vlds((vector_u32 &)s2, (__ubuf__ uint32_t *)(inv_buf + (mul_11)), 0, E2B_B32);
            const int32_t mul_12 = mul_6 + 384;
            vector_bf16 y3;
            vlds(y3, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_12)), 0, NORM);
            const int32_t mul_13 = mul_7 + 24;
            vector_u32 s3;
            vlds((vector_u32 &)s3, (__ubuf__ uint32_t *)(inv_buf + (mul_13)), 0, E2B_B32);
            vector_bf16 &reinterpret_8 = (vector_bf16 &)s0;
            vector_bf16 x0;
            vmul(x0, y0_, reinterpret_8, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_9 = (vector_bf16 &)s1;
            vector_bf16 x1;
            vmul(x1, y1_, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_10 = (vector_bf16 &)s2;
            vector_bf16 x2;
            vmul(x2, y2, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_11 = (vector_bf16 &)s3;
            vector_bf16 x3;
            vmul(x3, y3, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f4e2m1x2 fp0;
            vcvt(fp0, x0, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp1;
            vcvt(fp1, x1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp2;
            vcvt(fp2, x2, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_f4e2m1x2 fp3;
            vcvt(fp3, x3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING);
            vector_u8 &reinterpret_12 = (vector_u8 &)fp0;
            vsts((vector_u8 &)reinterpret_12, (__ubuf__ uint8_t *)dst_q_half, mul_6, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_13 = (vector_u8 &)fp1;
            vsts((vector_u8 &)reinterpret_13, (__ubuf__ uint8_t *)dst_q_half, mul_8, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_14 = (vector_u8 &)fp2;
            vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_q_half, mul_10, PK4_B32, pset_b8(PAT_ALL));
            vector_u8 &reinterpret_15 = (vector_u8 &)fp3;
            vsts((vector_u8 &)reinterpret_15, (__ubuf__ uint8_t *)dst_q_half, mul_12, PK4_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_zip_s4_to_s16(__ubuf__ uint32_t *s0_u32, __ubuf__ uint32_t *s1_u32,
    __ubuf__ uint32_t *s2_u32, __ubuf__ uint32_t *s3_u32, __ubuf__ uint32_t *dst_u32, int32_t n_rows) {
    __VEC_SCOPE__ {
        vector_u32 a0;
        vlds((vector_u32 &)a0, (__ubuf__ uint32_t *)s0_u32, 0, NORM);
        vector_u32 c0;
        vlds((vector_u32 &)c0, (__ubuf__ uint32_t *)s2_u32, 0, NORM);
        vector_u32 interleave;
        vector_u32 interleave_1;
        vintlv((vector_u32 &)interleave, (vector_u32 &)interleave_1, (vector_u32 &)a0, (vector_u32 &)c0);
        vector_u32 b0;
        vlds((vector_u32 &)b0, (__ubuf__ uint32_t *)s1_u32, 0, NORM);
        vector_u32 d0;
        vlds((vector_u32 &)d0, (__ubuf__ uint32_t *)s3_u32, 0, NORM);
        vector_u32 interleave_2;
        vector_u32 interleave_3;
        vintlv((vector_u32 &)interleave_2, (vector_u32 &)interleave_3, (vector_u32 &)b0, (vector_u32 &)d0);
        vsts((vector_u32 &)interleave, (vector_u32 &)interleave_2, (__ubuf__ uint32_t *)dst_u32, 0, INTLV_B32,
            pset_b8(PAT_ALL));
        vsts((vector_u32 &)interleave_1, (vector_u32 &)interleave_3, (__ubuf__ uint32_t *)dst_u32, 128, INTLV_B32,
            pset_b8(PAT_ALL));
        if (n_rows > 64) {
            vector_u32 a1;
            vlds((vector_u32 &)a1, (__ubuf__ uint32_t *)s0_u32, 64, NORM);
            vector_u32 c1;
            vlds((vector_u32 &)c1, (__ubuf__ uint32_t *)s2_u32, 64, NORM);
            vector_u32 interleave_4;
            vector_u32 interleave_5;
            vintlv((vector_u32 &)interleave_4, (vector_u32 &)interleave_5, (vector_u32 &)a1, (vector_u32 &)c1);
            vector_u32 b1;
            vlds((vector_u32 &)b1, (__ubuf__ uint32_t *)s1_u32, 64, NORM);
            vector_u32 d1;
            vlds((vector_u32 &)d1, (__ubuf__ uint32_t *)s3_u32, 64, NORM);
            vector_u32 interleave_6;
            vector_u32 interleave_7;
            vintlv((vector_u32 &)interleave_6, (vector_u32 &)interleave_7, (vector_u32 &)b1, (vector_u32 &)d1);
            vsts((vector_u32 &)interleave_4, (vector_u32 &)interleave_6, (__ubuf__ uint32_t *)dst_u32, 256, INTLV_B32,
                pset_b8(PAT_ALL));
            vsts((vector_u32 &)interleave_5, (vector_u32 &)interleave_7, (__ubuf__ uint32_t *)dst_u32, 384, INTLV_B32,
                pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_unpermute_3x8_512(__ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk,
    __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 3);
        vector_f32 z_f32;
        vbr(z_f32, (float)(0.0f));
        for (uint16_t ti = 0; ti < rows; ti += 1) {
            const int32_t mb = ti * 8;
            const int32_t base_r = ti * 4096;
            const int32_t r0 = ti * 512;
            const int32_t r1 = r0 + 128;
            const int32_t r2 = r0 + 256;
            const int32_t r3 = r0 + 384;
            vector_f32 ae_1_state;
            vmov(ae_1_state, z_f32);
            vector_f32 ao_1_state;
            vmov(ao_1_state, z_f32);
            vector_f32 be_1_state;
            vmov(be_1_state, z_f32);
            vector_f32 bo_1_state;
            vmov(bo_1_state, z_f32);
            vector_f32 ce_1_state;
            vmov(ce_1_state, z_f32);
            vector_f32 co_1_state;
            vmov(co_1_state, z_f32);
            vector_f32 de_1_state;
            vmov(de_1_state, z_f32);
            vector_f32 do_1_state;
            vmov(do_1_state, z_f32);
            for (uint16_t k = 0; k < 8; k += 1) {
                vector_f32 &ae_carry = (vector_f32 &)ae_1_state;
                vector_f32 &ao_carry = (vector_f32 &)ao_1_state;
                vector_f32 &be_carry = (vector_f32 &)be_1_state;
                vector_f32 &bo_carry = (vector_f32 &)bo_1_state;
                vector_f32 &ce_carry = (vector_f32 &)ce_1_state;
                vector_f32 &co_carry = (vector_f32 &)co_1_state;
                vector_f32 &de_carry = (vector_f32 &)de_1_state;
                vector_f32 &do_carry = (vector_f32 &)do_1_state;
                const int32_t add = mb + k;
                vector_s32 pos_k;
                vlds((vector_u32 &)pos_k, (__ubuf__ uint32_t *)r2s_chunk, add, BRC_B32);
                vector_bool m_ok = pset_b32(PAT_ALL);
                vcmps_ge(m_ok, pos_k, (int32_t)(0), pset_b8(PAT_ALL));
                vector_f32 load;
                vlds(load, (__ubuf__ float *)prob_chunk, add, BRC_B32);
                vector_f32 pk;
                vsel(pk, load, z_f32, m_ok);
                const int32_t k_off = base_r + (k * 512);
                vector_bf16 vak;
                vlds(vak, (__ubuf__ bfloat16_t *)y_in, k_off, NORM);
                vector_f32 cast;
                vcvt(cast, vak, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select;
                vsel(select, cast, z_f32, m_ok);
                vmula(ae_carry, select, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, vak, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_1;
                vsel(select_1, cast_1, z_f32, m_ok);
                vmula(ao_carry, select_1, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vbk;
                vlds(vbk, (__ubuf__ bfloat16_t *)y_in, k_off + 128, NORM);
                vector_f32 cast_2;
                vcvt(cast_2, vbk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_2;
                vsel(select_2, cast_2, z_f32, m_ok);
                vmula(be_carry, select_2, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_3;
                vcvt(cast_3, vbk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_3;
                vsel(select_3, cast_3, z_f32, m_ok);
                vmula(bo_carry, select_3, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vck;
                vlds(vck, (__ubuf__ bfloat16_t *)y_in, k_off + 256, NORM);
                vector_f32 cast_4;
                vcvt(cast_4, vck, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_4;
                vsel(select_4, cast_4, z_f32, m_ok);
                vmula(ce_carry, select_4, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_5;
                vcvt(cast_5, vck, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_5;
                vsel(select_5, cast_5, z_f32, m_ok);
                vmula(co_carry, select_5, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vdk;
                vlds(vdk, (__ubuf__ bfloat16_t *)y_in, k_off + 384, NORM);
                vector_f32 cast_6;
                vcvt(cast_6, vdk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_6;
                vsel(select_6, cast_6, z_f32, m_ok);
                vmula(de_carry, select_6, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, vdk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_7;
                vsel(select_7, cast_7, z_f32, m_ok);
                vmula(do_carry, select_7, pk, pset_b8(PAT_ALL), MODE_ZEROING);
            }
            vector_f32 ae_1;
            vmov(ae_1, ae_1_state);
            vector_f32 ao_1;
            vmov(ao_1, ao_1_state);
            vector_f32 be_1;
            vmov(be_1, be_1_state);
            vector_f32 bo_1;
            vmov(bo_1, bo_1_state);
            vector_f32 ce_1;
            vmov(ce_1, ce_1_state);
            vector_f32 co_1;
            vmov(co_1, co_1_state);
            vector_f32 de_1;
            vmov(de_1, de_1_state);
            vector_f32 do_1;
            vmov(do_1, do_1_state);
            vector_bf16 c0e;
            vcvt(c0e, ae_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c0o;
            vcvt(c0o, ao_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret = (vector_u16 &)c0e;
            vector_u16 &reinterpret_1 = (vector_u16 &)c0o;
            vector_u16 bitwise_or;
            vor(bitwise_or, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_2 = (vector_bf16 &)bitwise_or;
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c1e;
            vcvt(c1e, be_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c1o;
            vcvt(c1o, bo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_3 = (vector_u16 &)c1e;
            vector_u16 &reinterpret_4 = (vector_u16 &)c1o;
            vector_u16 bitwise_or_1;
            vor(bitwise_or_1, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_5 = (vector_bf16 &)bitwise_or_1;
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c2e;
            vcvt(c2e, ce_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c2o;
            vcvt(c2o, co_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_6 = (vector_u16 &)c2e;
            vector_u16 &reinterpret_7 = (vector_u16 &)c2o;
            vector_u16 bitwise_or_2;
            vor(bitwise_or_2, reinterpret_6, reinterpret_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_8 = (vector_bf16 &)bitwise_or_2;
            vsts((vector_u16 &)reinterpret_8, (__ubuf__ uint16_t *)(out_buf + (r2)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c3e;
            vcvt(c3e, de_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c3o;
            vcvt(c3o, do_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_9 = (vector_u16 &)c3e;
            vector_u16 &reinterpret_10 = (vector_u16 &)c3o;
            vector_u16 bitwise_or_3;
            vor(bitwise_or_3, reinterpret_9, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_11 = (vector_bf16 &)bitwise_or_3;
            vsts((vector_u16 &)reinterpret_11, (__ubuf__ uint16_t *)(out_buf + (r3)), 0, NORM_B16, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_unpermute_3x8_512_1(
    __ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk, __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf) {
    __VEC_SCOPE__ {
        vector_f32 z_f32;
        vbr(z_f32, (float)(0.0f));
        for (uint16_t ti = 0; ti < 3; ti += 1) {
            const int32_t mb = ti * 8;
            const int32_t base_r = ti * 4096;
            const int32_t r0 = ti * 512;
            const int32_t r1 = r0 + 128;
            const int32_t r2 = r0 + 256;
            const int32_t r3 = r0 + 384;
            vector_f32 ae_1_state;
            vmov(ae_1_state, z_f32);
            vector_f32 ao_1_state;
            vmov(ao_1_state, z_f32);
            vector_f32 be_1_state;
            vmov(be_1_state, z_f32);
            vector_f32 bo_1_state;
            vmov(bo_1_state, z_f32);
            vector_f32 ce_1_state;
            vmov(ce_1_state, z_f32);
            vector_f32 co_1_state;
            vmov(co_1_state, z_f32);
            vector_f32 de_1_state;
            vmov(de_1_state, z_f32);
            vector_f32 do_1_state;
            vmov(do_1_state, z_f32);
            for (uint16_t k = 0; k < 8; k += 1) {
                vector_f32 &ae_carry = (vector_f32 &)ae_1_state;
                vector_f32 &ao_carry = (vector_f32 &)ao_1_state;
                vector_f32 &be_carry = (vector_f32 &)be_1_state;
                vector_f32 &bo_carry = (vector_f32 &)bo_1_state;
                vector_f32 &ce_carry = (vector_f32 &)ce_1_state;
                vector_f32 &co_carry = (vector_f32 &)co_1_state;
                vector_f32 &de_carry = (vector_f32 &)de_1_state;
                vector_f32 &do_carry = (vector_f32 &)do_1_state;
                const int32_t add = mb + k;
                vector_s32 pos_k;
                vlds((vector_u32 &)pos_k, (__ubuf__ uint32_t *)r2s_chunk, add, BRC_B32);
                vector_bool m_ok = pset_b32(PAT_ALL);
                vcmps_ge(m_ok, pos_k, (int32_t)(0), pset_b8(PAT_ALL));
                vector_f32 load;
                vlds(load, (__ubuf__ float *)prob_chunk, add, BRC_B32);
                vector_f32 pk;
                vsel(pk, load, z_f32, m_ok);
                const int32_t k_off = base_r + (k * 512);
                vector_bf16 vak;
                vlds(vak, (__ubuf__ bfloat16_t *)y_in, k_off, NORM);
                vector_f32 cast;
                vcvt(cast, vak, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select;
                vsel(select, cast, z_f32, m_ok);
                vmula(ae_carry, select, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, vak, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_1;
                vsel(select_1, cast_1, z_f32, m_ok);
                vmula(ao_carry, select_1, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vbk;
                vlds(vbk, (__ubuf__ bfloat16_t *)y_in, k_off + 128, NORM);
                vector_f32 cast_2;
                vcvt(cast_2, vbk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_2;
                vsel(select_2, cast_2, z_f32, m_ok);
                vmula(be_carry, select_2, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_3;
                vcvt(cast_3, vbk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_3;
                vsel(select_3, cast_3, z_f32, m_ok);
                vmula(bo_carry, select_3, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vck;
                vlds(vck, (__ubuf__ bfloat16_t *)y_in, k_off + 256, NORM);
                vector_f32 cast_4;
                vcvt(cast_4, vck, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_4;
                vsel(select_4, cast_4, z_f32, m_ok);
                vmula(ce_carry, select_4, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_5;
                vcvt(cast_5, vck, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_5;
                vsel(select_5, cast_5, z_f32, m_ok);
                vmula(co_carry, select_5, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vdk;
                vlds(vdk, (__ubuf__ bfloat16_t *)y_in, k_off + 384, NORM);
                vector_f32 cast_6;
                vcvt(cast_6, vdk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_6;
                vsel(select_6, cast_6, z_f32, m_ok);
                vmula(de_carry, select_6, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, vdk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_7;
                vsel(select_7, cast_7, z_f32, m_ok);
                vmula(do_carry, select_7, pk, pset_b8(PAT_ALL), MODE_ZEROING);
            }
            vector_bf16 c0e;
            vcvt(c0e, ae_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c0o;
            vcvt(c0o, ao_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret = (vector_u16 &)c0e;
            vector_u16 &reinterpret_1 = (vector_u16 &)c0o;
            vector_u16 bitwise_or;
            vor(bitwise_or, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_2 = (vector_bf16 &)bitwise_or;
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c1e;
            vcvt(c1e, be_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c1o;
            vcvt(c1o, bo_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_3 = (vector_u16 &)c1e;
            vector_u16 &reinterpret_4 = (vector_u16 &)c1o;
            vector_u16 bitwise_or_1;
            vor(bitwise_or_1, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_5 = (vector_bf16 &)bitwise_or_1;
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c2e;
            vcvt(c2e, ce_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c2o;
            vcvt(c2o, co_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_6 = (vector_u16 &)c2e;
            vector_u16 &reinterpret_7 = (vector_u16 &)c2o;
            vector_u16 bitwise_or_2;
            vor(bitwise_or_2, reinterpret_6, reinterpret_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_8 = (vector_bf16 &)bitwise_or_2;
            vsts((vector_u16 &)reinterpret_8, (__ubuf__ uint16_t *)(out_buf + (r2)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c3e;
            vcvt(c3e, de_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c3o;
            vcvt(c3o, do_1_state, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_9 = (vector_u16 &)c3e;
            vector_u16 &reinterpret_10 = (vector_u16 &)c3o;
            vector_u16 bitwise_or_3;
            vor(bitwise_or_3, reinterpret_9, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_11 = (vector_bf16 &)bitwise_or_3;
            vsts((vector_u16 &)reinterpret_11, (__ubuf__ uint16_t *)(out_buf + (r3)), 0, NORM_B16, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_unpermute_3x8_512_2(__ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk,
    __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 3);
        vector_f32 z_f32;
        vbr(z_f32, (float)(0.0f));
        for (uint16_t ti = 0; ti < rows; ti += 1) {
            const int32_t mb = ti * 8;
            const int32_t base_r = ti * 4096;
            const int32_t r0 = ti * 512;
            const int32_t r1 = r0 + 128;
            const int32_t r2 = r0 + 256;
            const int32_t r3 = r0 + 384;
            vector_f32 ae_1_state;
            vmov(ae_1_state, z_f32);
            vector_f32 ao_1_state;
            vmov(ao_1_state, z_f32);
            vector_f32 be_1_state;
            vmov(be_1_state, z_f32);
            vector_f32 bo_1_state;
            vmov(bo_1_state, z_f32);
            vector_f32 ce_1_state;
            vmov(ce_1_state, z_f32);
            vector_f32 co_1_state;
            vmov(co_1_state, z_f32);
            vector_f32 de_1_state;
            vmov(de_1_state, z_f32);
            vector_f32 do_1_state;
            vmov(do_1_state, z_f32);
            for (uint16_t k = 0; k < 8; k += 1) {
                vector_f32 &ae_carry = (vector_f32 &)ae_1_state;
                vector_f32 &ao_carry = (vector_f32 &)ao_1_state;
                vector_f32 &be_carry = (vector_f32 &)be_1_state;
                vector_f32 &bo_carry = (vector_f32 &)bo_1_state;
                vector_f32 &ce_carry = (vector_f32 &)ce_1_state;
                vector_f32 &co_carry = (vector_f32 &)co_1_state;
                vector_f32 &de_carry = (vector_f32 &)de_1_state;
                vector_f32 &do_carry = (vector_f32 &)do_1_state;
                const int32_t add = mb + k;
                vector_s32 pos_k;
                vlds((vector_u32 &)pos_k, (__ubuf__ uint32_t *)r2s_chunk, add, BRC_B32);
                vector_bool m_ok = pset_b32(PAT_ALL);
                vcmps_ge(m_ok, pos_k, (int32_t)(0), pset_b8(PAT_ALL));
                vector_f32 load;
                vlds(load, (__ubuf__ float *)prob_chunk, add, BRC_B32);
                vector_f32 pk;
                vsel(pk, load, z_f32, m_ok);
                const int32_t k_off = base_r + (k * 512);
                vector_bf16 vak;
                vlds(vak, (__ubuf__ bfloat16_t *)y_in, k_off, NORM);
                vector_f32 cast;
                vcvt(cast, vak, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select;
                vsel(select, cast, z_f32, m_ok);
                vmula(ae_carry, select, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_1;
                vcvt(cast_1, vak, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_1;
                vsel(select_1, cast_1, z_f32, m_ok);
                vmula(ao_carry, select_1, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vbk;
                vlds(vbk, (__ubuf__ bfloat16_t *)y_in, k_off + 128, NORM);
                vector_f32 cast_2;
                vcvt(cast_2, vbk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_2;
                vsel(select_2, cast_2, z_f32, m_ok);
                vmula(be_carry, select_2, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_3;
                vcvt(cast_3, vbk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_3;
                vsel(select_3, cast_3, z_f32, m_ok);
                vmula(bo_carry, select_3, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vck;
                vlds(vck, (__ubuf__ bfloat16_t *)y_in, k_off + 256, NORM);
                vector_f32 cast_4;
                vcvt(cast_4, vck, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_4;
                vsel(select_4, cast_4, z_f32, m_ok);
                vmula(ce_carry, select_4, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_5;
                vcvt(cast_5, vck, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_5;
                vsel(select_5, cast_5, z_f32, m_ok);
                vmula(co_carry, select_5, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 vdk;
                vlds(vdk, (__ubuf__ bfloat16_t *)y_in, k_off + 384, NORM);
                vector_f32 cast_6;
                vcvt(cast_6, vdk, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 select_6;
                vsel(select_6, cast_6, z_f32, m_ok);
                vmula(de_carry, select_6, pk, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 cast_7;
                vcvt(cast_7, vdk, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 select_7;
                vsel(select_7, cast_7, z_f32, m_ok);
                vmula(do_carry, select_7, pk, pset_b8(PAT_ALL), MODE_ZEROING);
            }
            vector_f32 ae_1;
            vmov(ae_1, ae_1_state);
            vector_f32 ao_1;
            vmov(ao_1, ao_1_state);
            vector_f32 be_1;
            vmov(be_1, be_1_state);
            vector_f32 bo_1;
            vmov(bo_1, bo_1_state);
            vector_f32 ce_1;
            vmov(ce_1, ce_1_state);
            vector_f32 co_1;
            vmov(co_1, co_1_state);
            vector_f32 de_1;
            vmov(de_1, de_1_state);
            vector_f32 do_1;
            vmov(do_1, do_1_state);
            vector_bf16 c0e;
            vcvt(c0e, ae_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c0o;
            vcvt(c0o, ao_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret = (vector_u16 &)c0e;
            vector_u16 &reinterpret_1 = (vector_u16 &)c0o;
            vector_u16 bitwise_or;
            vor(bitwise_or, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_2 = (vector_bf16 &)bitwise_or;
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c1e;
            vcvt(c1e, be_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c1o;
            vcvt(c1o, bo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_3 = (vector_u16 &)c1e;
            vector_u16 &reinterpret_4 = (vector_u16 &)c1o;
            vector_u16 bitwise_or_1;
            vor(bitwise_or_1, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_5 = (vector_bf16 &)bitwise_or_1;
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c2e;
            vcvt(c2e, ce_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c2o;
            vcvt(c2o, co_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_6 = (vector_u16 &)c2e;
            vector_u16 &reinterpret_7 = (vector_u16 &)c2o;
            vector_u16 bitwise_or_2;
            vor(bitwise_or_2, reinterpret_6, reinterpret_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_8 = (vector_bf16 &)bitwise_or_2;
            vsts((vector_u16 &)reinterpret_8, (__ubuf__ uint16_t *)(out_buf + (r2)), 0, NORM_B16, pset_b8(PAT_ALL));
            vector_bf16 c3e;
            vcvt(c3e, de_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vector_bf16 c3o;
            vcvt(c3o, do_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_u16 &reinterpret_9 = (vector_u16 &)c3e;
            vector_u16 &reinterpret_10 = (vector_u16 &)c3o;
            vector_u16 bitwise_or_3;
            vor(bitwise_or_3, reinterpret_9, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 &reinterpret_11 = (vector_bf16 &)bitwise_or_3;
            vsts((vector_u16 &)reinterpret_11, (__ubuf__ uint16_t *)(out_buf + (r3)), 0, NORM_B16, pset_b8(PAT_ALL));
        }
    }
}

} // namespace ascrip

__aicore__ inline void local_moe_ffn_mixed_w4a4_w8a8_vec(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_e4m3_, GM_ADDR x_shared_scale_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_H_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, GM_ADDR workspace) {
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
    const int32_t gid = GetCubeIdx();
    const int32_t sb = GetSubBlockIdx();
    const int32_t vid = (gid * 2) + sb;
    const int32_t sb_row = sb * 128;
    const Tensor<int32_t, Position::UB> ub_idx((uint64_t)(0));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(512), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_work((uint64_t)(131584), (uint64_t)(24576));
    const Tensor<uint8_t, Position::UB> ub_h_s0((uint64_t)(180736));
    const Tensor<uint8_t, Position::UB> ub_h_s1((uint64_t)(181248));
    const Tensor<uint8_t, Position::UB> ub_h_s2((uint64_t)(181760));
    const Buff<uint8_t, Position::UB, 2> ub_h_q((uint64_t)(182272), (uint64_t)(16384));
    const Tensor<uint8_t, Position::UB> ub_h_s3((uint64_t)(215040));
    const Buff<uint8_t, Position::UB, 2> ub_h_sp((uint64_t)(215552), (uint64_t)(2048));
    const Tensor<bfloat16_t, Position::UB> slot_30 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_28 = ub_work.slot[0];
    const Tensor<float, Position::UB> view_29 = ub_work.slot[0].as<float>();
    const Tensor<float, Position::UB> view_30 = ub_work.slot[0].as<float>();
    const Tensor<float, Position::UB> sh_cg_ub = ub_work.slot[0].as<float>();
    const Tensor<bfloat16_t, Position::UB> slot_31 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_31 = ub_work.slot[0][1536];
    const Tensor<float, Position::UB> view_32 = ub_work.slot[0].as<float>()[768];
    const Tensor<float, Position::UB> sh_inv_ub = ub_work.slot[0].as<float>()[768];
    const Tensor<bfloat16_t, Position::UB> slot_32 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_33 = ub_work.slot[0];
    const Tensor<int32_t, Position::UB> view_34 = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> route_ub = ub_work.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_33 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_35 = ub_work.slot[0][512];
    const Tensor<int32_t, Position::UB> view_36 = ub_work.slot[0].as<int32_t>()[256];
    const Tensor<int32_t, Position::UB> eo_ub = ub_work.slot[0].as<int32_t>()[256];
    const Tensor<bfloat16_t, Position::UB> slot_34 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_37 = ub_work.slot[1];
    const Tensor<int32_t, Position::UB> view_38 = ub_work.slot[1].as<int32_t>();
    const Tensor<int32_t, Position::UB> tb_ub = ub_work.slot[1].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_35 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_39 = ub_work.slot[0][2560];
    const Tensor<uint16_t, Position::UB> view_40 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<uint16_t, Position::UB> shq_out_u16 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<bfloat16_t, Position::UB> slot_36 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_41 = ub_work.slot[0][2560];
    const Tensor<uint8_t, Position::UB> view_42 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> shq_out_u8 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<bfloat16_t, Position::UB> slot_37 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_43 = ub_work.slot[0][8704];
    const Tensor<uint8_t, Position::UB> view_44 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_45 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> shq_sc_48x8 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<bfloat16_t, Position::UB> slot_38 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_46 = ub_work.slot[0][8704];
    const Tensor<uint8_t, Position::UB> view_47 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_48 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_49 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> shq_sc_2x192 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<bfloat16_t, Position::UB> slot_39 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_50 = ub_work.slot[0][2560];
    const Tensor<uint8_t, Position::UB> view_51 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> view_52 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> view_53 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> xf_mx4_ub = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<bfloat16_t, Position::UB> slot_40 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_54 = ub_work.slot[1];
    const Tensor<uint8_t, Position::UB> view_55 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> view_56 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> view_57 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> s0_ub = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint32_t, Position::UB> view_58 = ub_h_s0.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s0_u32 = ub_h_s0.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_59 = ub_h_s1.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s1_u32 = ub_h_s1.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_60 = ub_h_s2.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s2_u32 = ub_h_s2.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_61 = ub_h_s3.as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s3_u32 = ub_h_s3.as<uint32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_41 = ub_cv_u.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_62 = ub_cv_u.slot[0][2048];
    const Tensor<uint32_t, Position::UB> view_63 = ub_cv_u.slot[0].as<uint32_t>()[1024];
    const Tensor<uint32_t, Position::UB> inv_cv_u32_0 = ub_cv_u.slot[0].as<uint32_t>()[1024];
    const Tensor<bfloat16_t, Position::UB> slot_42 = ub_cv_u.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_64 = ub_cv_u.slot[1][2048];
    const Tensor<uint32_t, Position::UB> view_65 = ub_cv_u.slot[1].as<uint32_t>()[1024];
    const Tensor<uint32_t, Position::UB> inv_cv_u32_1 = ub_cv_u.slot[1].as<uint32_t>()[1024];
    const Tensor<bfloat16_t, Position::UB> slot_43 = ub_cv_g.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_66 = ub_cv_g.slot[0];
    const Tensor<int32_t, Position::UB> view_67 = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_ep_ub = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_ep_chunks = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_44 = ub_cv_u.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_68 = ub_cv_u.slot[0];
    const Tensor<float, Position::UB> view_69 = ub_cv_u.slot[0].as<float>();
    const Tensor<float, Position::UB> prob_ep_ub = ub_cv_u.slot[0].as<float>();
    const Tensor<float, Position::UB> prob_ep_chunks = ub_cv_u.slot[0].as<float>();
    const Tensor<bfloat16_t, Position::UB> slot_45 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_70 = ub_work.slot[0];
    const Tensor<int32_t, Position::UB> view_71 = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_on_ub = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_on_chunks = ub_work.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_46 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_72 = ub_work.slot[0][1536];
    const Tensor<float, Position::UB> view_73 = ub_work.slot[0].as<float>()[768];
    const Tensor<float, Position::UB> prob_on_ub = ub_work.slot[0].as<float>()[768];
    const Tensor<float, Position::UB> prob_on_chunks = ub_work.slot[0].as<float>()[768];
    const Tensor<bfloat16_t, Position::UB> slot_47 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> out_on_ub = ub_work.slot[0][3072];
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_idx_ready;
    SEvent<PIPE_S, PIPE_MTE2, 0, 0> ev_idx_s2m2;
    SEvent<PIPE_V, PIPE_MTE2, 0, 3> ev_pwin_v2m2;
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_r_v2s;
    SEvent<PIPE_S, PIPE_V, 0, 0> ev_r_s2v;
    SEvent<PIPE_V, PIPE_MTE2, 0, 3> ev_r_v2m2;
    SEvent<PIPE_MTE3, PIPE_V, 0, 3> ev_r_m32v;
    SEvent<PIPE_S, PIPE_MTE3, 0, 0> ev_r_s2m3;
    SEvent<PIPE_MTE3, PIPE_S, 0, 0> ev_r_off_m32s;
    DEvent<PIPE_MTE2, PIPE_V, 0, 0, 1> ev_gu_ready;
    DEvent<PIPE_V, PIPE_MTE2, 2, 0, 1> ev_gu_valid;
    SEvent<PIPE_MTE2, PIPE_V, 0, 2> ev_s0_ready;
    SEvent<PIPE_V, PIPE_MTE2, 1, 2> ev_s0_valid;
    DEvent<PIPE_V, PIPE_MTE3, 0, 0, 1> ev_h_ready;
    DEvent<PIPE_MTE3, PIPE_V, 2, 0, 1> ev_h_valid;
    SEvent<PIPE_V, PIPE_MTE3, 0, 2> ev_hs_ready;
    SEvent<PIPE_MTE3, PIPE_V, 1, 2> ev_hs_valid;
    const int32_t mul_1 = G2_tile_m * 256;
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0)));
    const int32_t mul_2 = G2_tile_m * 16;
    const int32_t add_986 = mul_1 + mul_2;
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1)));
    const int32_t mul_3 = R * 288;
    const int32_t add_987 = add_986 + mul_3;
    const GMTensor<uint8_t> x_flat_mx4((__gm__ uint8_t *)(workspace + (add_986)));
    const int32_t mul_4 = G2_hrows * 256;
    const int32_t add_988 = add_987 + mul_4;
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_987)));
    const int32_t mul_5 = G2_hrows * 16;
    const int32_t add_989 = add_988 + mul_5;
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_988)));
    const int32_t mul_6 = H * Eh_pad;
    const int32_t mul_305 = mul_6 * 4;
    const int32_t add_990 = add_989 + mul_305;
    const GMTensor<int32_t> tile_base_ws((__gm__ int32_t *)(workspace + (add_989)));
    const int32_t mul_7 = VH * Eh_pad;
    const int32_t mul_306 = mul_7 * 4;
    const int32_t add_991 = add_990 + mul_306;
    const GMTensor<int32_t> local_hist((__gm__ int32_t *)(workspace + (add_990)));
    const int32_t add_992 = add_991 + mul_306;
    const GMTensor<int32_t> core_base((__gm__ int32_t *)(workspace + (add_991)));
    const int32_t add_993 = add_992 + mul_305;
    const GMTensor<int32_t> expert_counts((__gm__ int32_t *)(workspace + (add_992)));
    const GMTensor<int32_t> expert_offsets((__gm__ int32_t *)(workspace + (add_993)));
    const GMTensor<int32_t> head0_done_ws((__gm__ int32_t *)(workspace + (add_993 + mul_305)));
    // sync.mutex vc id=0: the producer side; its 2 tokens are drained before the return
    VEC_READY<PIPE_V>(1);
    VEC_READY<PIPE_V>(1);
    // sync.mutex vc id=2: the producer side; its 4 tokens are drained before the return
    const int32_t idiv_105 = M0 / 128;
    const int32_t idiv_106 = M0 % 128;
    const bool idiv_107 = idiv_106 != 0;
    const bool idiv_108 = M0 < 0;
    const bool idiv_110 = idiv_108 == false;
    const bool idiv_111 = idiv_107 && idiv_110;
    const int32_t idiv_112 = (idiv_111) ? (1) : (0);
    const int32_t t0_sh = idiv_105 + idiv_112;
    const int32_t idiv_113 = M1 / 128;
    const int32_t idiv_114 = M1 % 128;
    const bool idiv_115 = idiv_114 != 0;
    const bool idiv_116 = M1 < 0;
    const bool idiv_118 = idiv_116 == false;
    const bool idiv_119 = idiv_115 && idiv_118;
    const int32_t idiv_120 = (idiv_119) ? (1) : (0);
    const int32_t t1_sh = idiv_113 + idiv_120;
    const int32_t idiv_121 = M2 / 128;
    const int32_t idiv_122 = M2 % 128;
    const bool idiv_123 = idiv_122 != 0;
    const bool idiv_124 = M2 < 0;
    const bool idiv_126 = idiv_124 == false;
    const bool idiv_127 = idiv_123 && idiv_126;
    const int32_t idiv_128 = (idiv_127) ? (1) : (0);
    const int32_t t2_sh = idiv_121 + idiv_128;
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_129 = rem_sh_tiles / G;
    const int32_t idiv_130 = rem_sh_tiles % G;
    const bool idiv_131 = idiv_130 != 0;
    const bool idiv_132 = rem_sh_tiles < 0;
    const bool idiv_133 = G < 0;
    const bool idiv_134 = idiv_132 == idiv_133;
    const bool idiv_135 = idiv_131 && idiv_134;
    const int32_t idiv_136 = (idiv_135) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_129 + idiv_136;
    const int32_t odd_sh = my_sh_tiles & 1;
    const int32_t idiv_137 = my_sh_tiles / 2;
    const int32_t idiv_138 = my_sh_tiles % 2;
    const bool idiv_139 = idiv_138 != 0;
    const bool idiv_140 = my_sh_tiles < 0;
    const bool idiv_142 = idiv_140 == false;
    const bool idiv_143 = idiv_139 && idiv_142;
    const int32_t idiv_144 = (idiv_143) ? (1) : (0);
    const int32_t n_sh_waves = idiv_137 + idiv_144;
    const bool cmp = has_mod != 0;
    int32_t n_sh_stripes_state = 0;
    if (cmp) {
        n_sh_stripes_state = 32;
    } else {
        n_sh_stripes_state = 16;
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state);
    const int32_t n_sh_h_chunks = n_sh_stripes / 2;
    const int32_t sb_sh_row = sb * 64;
    const int32_t idiv_145 = R / V;
    const int32_t idiv_146 = R % V;
    const bool idiv_147 = idiv_146 != 0;
    const bool idiv_149 = V < 0;
    const bool idiv_150 = false == idiv_149;
    const bool idiv_151 = idiv_147 && idiv_150;
    const int32_t idiv_152 = (idiv_151) ? (1) : (0);
    const int32_t xf_r_per = idiv_145 + idiv_152;
    const int32_t xf_r_lo = Min(vid * xf_r_per, R);
    const int32_t xf_r_hi = Min((vid + 1) * xf_r_per, R);
    const int32_t max_ = Max(0, xf_r_hi - xf_r_lo);
    const int32_t idiv_153 = max_ / 24;
    const int32_t idiv_154 = max_ % 24;
    const bool idiv_155 = idiv_154 != 0;
    const bool idiv_156 = max_ < 0;
    const bool idiv_158 = idiv_156 == false;
    const bool idiv_159 = idiv_155 && idiv_158;
    const int32_t idiv_160 = (idiv_159) ? (1) : (0);
    const int32_t n_xf_b = idiv_153 + idiv_160;
    const int32_t idiv_161 = S / 16;
    const int32_t idiv_162 = S % 16;
    const bool idiv_163 = idiv_162 != 0;
    const bool idiv_167 = idiv_163 && true;
    const int32_t idiv_168 = (idiv_167) ? (1) : (0);
    const int32_t s_blocks = idiv_161 + idiv_168;
    const int32_t idiv_169 = s_blocks / V;
    const int32_t idiv_170 = s_blocks % V;
    const bool idiv_171 = idiv_170 != 0;
    const bool idiv_174 = false != idiv_149;
    const bool idiv_175 = idiv_171 && idiv_174;
    const int32_t idiv_176 = (idiv_175) ? (1) : (0);
    const int32_t q_blk = idiv_169 - idiv_176;
    const int32_t rm_blk = s_blocks - (q_blk * V);
    const int32_t b_lo = (vid * q_blk) + Min(vid, rm_blk);
    const bool cmp_59 = vid < rm_blk;
    int32_t extra_b_2_state = 0;
    if (cmp_59) {
        extra_b_2_state = 1;
    } else {
        extra_b_2_state = 0;
    }
    const int32_t extra_b_2 = (int32_t)(extra_b_2_state);
    const int32_t b_hi = (b_lo + q_blk) + extra_b_2;
    const int32_t r_s_lo = Min(b_lo * 16, S);
    const int32_t r_s_hi = Min(b_hi * 16, S);
    const int32_t n_route_elems = Max(0, r_s_hi - r_s_lo) * 8;
    const bool cmp_60 = my_sh_tiles > 0;
    int32_t gu_slot_v_8_state = 0;
    int32_t h_slot_v_8_state = 0;
    int32_t has_m1_w0_1_state = 0;
    int32_t m0_w0_1_state = 0;
    int32_t m1_w0_1_state = 0;
    if (cmp_60) {
        const bool cmp_61 = odd_sh != 0;
        int32_t has_m1_7_state = 0;
        int32_t m0_idx_6_state = 0;
        int32_t m1_idx_4_state = 0;
        if (cmp_61) {
            const int32_t m0_idx_5 = my_sh_tiles - 1;
            has_m1_7_state = 0;
            m0_idx_6_state = m0_idx_5;
            m1_idx_4_state = my_sh_tiles;
        } else {
            has_m1_7_state = 1;
            m0_idx_6_state = 0;
            m1_idx_4_state = 1;
        }
        const int32_t has_m1_7 = (int32_t)(has_m1_7_state);
        const int32_t m0_idx_6 = (int32_t)(m0_idx_6_state);
        const int32_t m1_idx_4 = (int32_t)(m1_idx_4_state);
        const int32_t add_110 = (m0_idx_6 + 1) + has_m1_7;
        int32_t gu_slot_v_5_state = 0;
        int32_t h_slot_v_5_state = 0;
        for (int32_t m_cur_q = m0_idx_6; m_cur_q < add_110; m_cur_q += 1) {
            const int32_t gu_slot_v_carry = (int32_t)(gu_slot_v_5_state);
            const int32_t h_slot_v_carry = (int32_t)(h_slot_v_5_state);
            const int32_t sh_tid_3 = ((G - 1) - gid) + (m_cur_q * G);
            const bool cmp_62 = sh_tid_3 < t0_sh;
            int32_t row_start_19_state = 0;
            int32_t vm_19_state = 0;
            if (cmp_62) {
                const int32_t row_start_15 = sh_tid_3 * 128;
                const int32_t vm_15 = Min(128, M0 - row_start_15);
                row_start_19_state = row_start_15;
                vm_19_state = vm_15;
            } else {
                const bool cmp_63 = sh_tid_3 < (t0_sh + t1_sh);
                int32_t row_start_18_state = 0;
                int32_t vm_18_state = 0;
                if (cmp_63) {
                    const int32_t local_t_6 = sh_tid_3 - t0_sh;
                    const int32_t row_start_16 = M0 + (local_t_6 * 128);
                    const int32_t vm_16 = Min(128, (M0 + M1) - row_start_16);
                    row_start_18_state = row_start_16;
                    vm_18_state = vm_16;
                } else {
                    const int32_t local_t_7 = (sh_tid_3 - t0_sh) - t1_sh;
                    const int32_t add_113 = M0 + M1;
                    const int32_t row_start_17 = add_113 + (local_t_7 * 128);
                    const int32_t vm_17 = Min(128, (add_113 + M2) - row_start_17);
                    row_start_18_state = row_start_17;
                    vm_18_state = vm_17;
                }
                const int32_t row_start_18 = (int32_t)(row_start_18_state);
                const int32_t vm_18 = (int32_t)(vm_18_state);
                row_start_19_state = row_start_18;
                vm_19_state = vm_18;
            }
            const int32_t row_start_19 = (int32_t)(row_start_19_state);
            const int32_t vm_19 = (int32_t)(vm_19_state);
            const int32_t local_q_rows = Min(64, Max(vm_19 - sb_sh_row, 0));
            const int32_t sh_r_lo = row_start_19 + sb_sh_row;
            const int32_t sh_r_hi = sh_r_lo + local_q_rows;
            const int32_t idiv_177 = local_q_rows / 2;
            const int32_t idiv_178 = local_q_rows % 2;
            const bool idiv_179 = idiv_178 != 0;
            const bool idiv_180 = local_q_rows < 0;
            const bool idiv_182 = idiv_180 == false;
            const bool idiv_183 = idiv_179 && idiv_182;
            const int32_t idiv_184 = (idiv_183) ? (1) : (0);
            const int32_t n_sh_q_b = idiv_177 + idiv_184;
            const bool cmp_64 = n_sh_q_b > 0;
            int32_t gu_slot_v_4_state = 0;
            int32_t h_slot_v_4_state = 0;
            if (cmp_64) {
                const int32_t rn_p0 = Min(2, local_q_rows);
                ev_gu_valid.wait();
                const Tensor<bfloat16_t, Position::UB> slot_147 = ub_work.get(gu_slot_v_carry);
                const Tensor<bfloat16_t, Position::UB> view_231 = ub_work.get(gu_slot_v_carry);
                const GMTensor<bfloat16_t> view_232 = x_shared[(sh_r_lo * 6144)];
                gm_to_ub_pad(view_231, view_232, 1, (rn_p0 * 6144) * 2, 0, 0, false, 0, 4);
                ev_gu_ready.set();
                const int32_t sub_113 = n_sh_q_b - 1;
                int32_t gu_slot_v_2_state = gu_slot_v_carry;
                int32_t h_slot_v_2_state = h_slot_v_carry;
                for (int32_t qb = 0; qb < sub_113; qb += 1) {
                    const int32_t gu_slot_v_carry_1 = (int32_t)(gu_slot_v_2_state);
                    const int32_t h_slot_v_carry_1 = (int32_t)(h_slot_v_2_state);
                    const int32_t r_nxt = sh_r_lo + ((qb + 1) * 2);
                    const int32_t rn_nxt = Min(2, sh_r_hi - r_nxt);
                    ev_gu_valid.wait();
                    const int32_t add_118 = gu_slot_v_carry_1 + 1;
                    const Tensor<bfloat16_t, Position::UB> slot_148 = ub_work.get(add_118);
                    const Tensor<bfloat16_t, Position::UB> view_233 = ub_work.get(add_118);
                    const GMTensor<bfloat16_t> view_234 = x_shared[(r_nxt * 6144)];
                    gm_to_ub_pad(view_233, view_234, 1, (rn_nxt * 6144) * 2, 0, 0, false, 0, 4);
                    ev_gu_ready.set();
                    const int32_t r0 = sh_r_lo + (qb * 2);
                    const int32_t rn = Min(2, sh_r_hi - r0);
                    ev_gu_ready.wait();
                    ev_h_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_149 = ub_work.get(gu_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> slot_150 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_235 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint16_t, Position::UB> view_236 = ub_h_q.get(h_slot_v_carry_1).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> view_237 = ub_h_q.get(h_slot_v_carry_1).as<uint16_t>();
                    const Tensor<uint8_t, Position::UB> slot_151 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_238 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_239 = ub_h_sp.get(h_slot_v_carry_1);
                    ascrip::vf_mx_quant_bf16_to_mxfp8_256(
                        slot_149.ptr(), view_237.ptr(), view_239.ptr(), (int32_t)(rn * 24));
                    ev_gu_valid.set();
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const GMTensor<uint8_t> view_240 = x_shared_e4m3[(r0 * 6144)];
                    const Tensor<uint8_t, Position::UB> slot_152 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_241 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_242 = ub_h_q.get(h_slot_v_carry_1);
                    ub_to_gm_pad(view_240, view_242, 1, rn * 6144, 0, 0);
                    const GMTensor<uint8_t> view_243 = x_shared_scale[(r0 * 192)];
                    const Tensor<uint8_t, Position::UB> slot_153 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_244 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_245 = ub_h_sp.get(h_slot_v_carry_1);
                    ub_to_gm_pad(view_243, view_245, 1, rn * 192, 0, 0);
                    ev_h_valid.set();
                    const int32_t h_slot_v_1 = h_slot_v_carry_1 + 1;
                    gu_slot_v_2_state = add_118;
                    h_slot_v_2_state = h_slot_v_1;
                }
                const int32_t gu_slot_v_2 = (int32_t)(gu_slot_v_2_state);
                const int32_t h_slot_v_2 = (int32_t)(h_slot_v_2_state);
                const int32_t r_lst = sh_r_lo + ((n_sh_q_b - 1) * 2);
                const int32_t rn_lst = Min(2, sh_r_hi - r_lst);
                ev_gu_ready.wait();
                ev_h_valid.wait();
                const Tensor<bfloat16_t, Position::UB> slot_154 = ub_work.get(gu_slot_v_2);
                const Tensor<uint8_t, Position::UB> slot_155 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_246 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint16_t, Position::UB> view_247 = ub_h_q.get(h_slot_v_2).as<uint16_t>();
                const Tensor<uint16_t, Position::UB> view_248 = ub_h_q.get(h_slot_v_2).as<uint16_t>();
                const Tensor<uint8_t, Position::UB> slot_156 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_249 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_250 = ub_h_sp.get(h_slot_v_2);
                ascrip::vf_mx_quant_bf16_to_mxfp8_256(
                    slot_154.ptr(), view_248.ptr(), view_250.ptr(), (int32_t)(rn_lst * 24));
                ev_gu_valid.set();
                ev_h_ready.set();
                const int32_t gu_slot_v_3 = gu_slot_v_2 + 1;
                ev_h_ready.wait();
                const GMTensor<uint8_t> view_251 = x_shared_e4m3[(r_lst * 6144)];
                const Tensor<uint8_t, Position::UB> slot_157 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_252 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_253 = ub_h_q.get(h_slot_v_2);
                ub_to_gm_pad(view_251, view_253, 1, rn_lst * 6144, 0, 0);
                const GMTensor<uint8_t> view_254 = x_shared_scale[(r_lst * 192)];
                const Tensor<uint8_t, Position::UB> slot_158 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_255 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_256 = ub_h_sp.get(h_slot_v_2);
                ub_to_gm_pad(view_254, view_256, 1, rn_lst * 192, 0, 0);
                ev_h_valid.set();
                const int32_t h_slot_v_3 = h_slot_v_2 + 1;
                gu_slot_v_4_state = gu_slot_v_3;
                h_slot_v_4_state = h_slot_v_3;
            } else {
                gu_slot_v_4_state = gu_slot_v_carry;
                h_slot_v_4_state = h_slot_v_carry;
            }
            const int32_t gu_slot_v_4 = (int32_t)(gu_slot_v_4_state);
            const int32_t h_slot_v_4 = (int32_t)(h_slot_v_4_state);
            gu_slot_v_5_state = gu_slot_v_4;
            h_slot_v_5_state = h_slot_v_4;
        }
        const int32_t gu_slot_v_5 = (int32_t)(gu_slot_v_5_state);
        const int32_t h_slot_v_5 = (int32_t)(h_slot_v_5_state);
        const bool cmp_65 = (gu_slot_v_5 & 1) != 0;
        int32_t gu_slot_v_7_state = 0;
        if (cmp_65) {
            ev_gu_valid.wait();
            ev_gu_ready.set();
            ev_gu_ready.wait();
            ev_gu_valid.set();
            gu_slot_v_7_state = gu_slot_v_5 + 1;
        } else {
            gu_slot_v_7_state = gu_slot_v_5;
        }
        const int32_t gu_slot_v_7 = (int32_t)(gu_slot_v_7_state);
        const bool cmp_66 = (h_slot_v_5 & 1) != 0;
        int32_t h_slot_v_7_state = 0;
        if (cmp_66) {
            ev_h_valid.wait();
            ev_h_ready.set();
            ev_h_ready.wait();
            ev_h_valid.set();
            h_slot_v_7_state = h_slot_v_5 + 1;
        } else {
            h_slot_v_7_state = h_slot_v_5;
        }
        const int32_t h_slot_v_7 = (int32_t)(h_slot_v_7_state);
        PipeBarrier<PIPE_ALL>();
        VEC_READY<PIPE_MTE3>(8);
        gu_slot_v_8_state = gu_slot_v_7;
        h_slot_v_8_state = h_slot_v_7;
        has_m1_w0_1_state = has_m1_7;
        m0_w0_1_state = m0_idx_6;
        m1_w0_1_state = m1_idx_4;
    } else {
        gu_slot_v_8_state = 0;
        h_slot_v_8_state = 0;
        has_m1_w0_1_state = 0;
        m0_w0_1_state = 0;
        m1_w0_1_state = 0;
    }
    const int32_t gu_slot_v_8 = (int32_t)(gu_slot_v_8_state);
    const int32_t h_slot_v_8 = (int32_t)(h_slot_v_8_state);
    const int32_t has_m1_w0_1 = (int32_t)(has_m1_w0_1_state);
    const int32_t m0_w0_1 = (int32_t)(m0_w0_1_state);
    const int32_t m1_w0_1 = (int32_t)(m1_w0_1_state);
    const bool cmp_67 = my_sh_tiles > 0;
    int32_t can_pair_w0_6_state = 0;
    int32_t h_base0_w0_2_state = 0;
    int32_t h_base1_w0_2_state = 0;
    int32_t local_a1_4_state = 0;
    int32_t local_b1_5_state = 0;
    int32_t local_vm0_w0_2_state = 0;
    int32_t local_vm1_w0_2_state = 0;
    int32_t nb_a1_4_state = 0;
    int32_t nb_tot1_4_state = 0;
    int32_t r_lo_a1_4_state = 0;
    int32_t r_lo_b1_5_state = 0;
    if (cmp_67) {
        const int32_t sub_124 = (G - 1) - gid;
        const int32_t sh_tid_4 = sub_124 + (m0_w0_1 * G);
        const bool cmp_68 = sh_tid_4 < t0_sh;
        int32_t mod_id_24_state = 0;
        int32_t vm_24_state = 0;
        if (cmp_68) {
            const int32_t row_start_20 = sh_tid_4 * 128;
            const int32_t vm_20 = Min(128, M0 - row_start_20);
            mod_id_24_state = 0;
            vm_24_state = vm_20;
        } else {
            const bool cmp_69 = sh_tid_4 < (t0_sh + t1_sh);
            int32_t mod_id_23_state = 0;
            int32_t vm_23_state = 0;
            if (cmp_69) {
                const int32_t local_t_8 = sh_tid_4 - t0_sh;
                const int32_t row_start_21 = M0 + (local_t_8 * 128);
                const int32_t vm_21 = Min(128, (M0 + M1) - row_start_21);
                mod_id_23_state = 1;
                vm_23_state = vm_21;
            } else {
                const int32_t local_t_9 = (sh_tid_4 - t0_sh) - t1_sh;
                const int32_t add_126 = M0 + M1;
                const int32_t row_start_22 = add_126 + (local_t_9 * 128);
                const int32_t vm_22 = Min(128, (add_126 + M2) - row_start_22);
                mod_id_23_state = 2;
                vm_23_state = vm_22;
            }
            const int32_t mod_id_23 = (int32_t)(mod_id_23_state);
            const int32_t vm_23 = (int32_t)(vm_23_state);
            mod_id_24_state = mod_id_23;
            vm_24_state = vm_23;
        }
        const int32_t mod_id_24 = (int32_t)(mod_id_24_state);
        const int32_t vm_24 = (int32_t)(vm_24_state);
        const bool cmp_70 = has_m1_w0_1 != 0;
        int32_t can_pair_w0_5_state = 0;
        int32_t vm_sh1_w0_1_state = 0;
        if (cmp_70) {
            const int32_t sh_tid_5 = sub_124 + (m1_w0_1 * G);
            const bool cmp_71 = sh_tid_5 < t0_sh;
            int32_t mod_id_29_state = 0;
            int32_t vm_29_state = 0;
            if (cmp_71) {
                const int32_t row_start_25 = sh_tid_5 * 128;
                const int32_t vm_25 = Min(128, M0 - row_start_25);
                mod_id_29_state = 0;
                vm_29_state = vm_25;
            } else {
                const bool cmp_72 = sh_tid_5 < (t0_sh + t1_sh);
                int32_t mod_id_28_state = 0;
                int32_t vm_28_state = 0;
                if (cmp_72) {
                    const int32_t local_t_10 = sh_tid_5 - t0_sh;
                    const int32_t row_start_26 = M0 + (local_t_10 * 128);
                    const int32_t vm_26 = Min(128, (M0 + M1) - row_start_26);
                    mod_id_28_state = 1;
                    vm_28_state = vm_26;
                } else {
                    const int32_t local_t_11 = (sh_tid_5 - t0_sh) - t1_sh;
                    const int32_t add_131 = M0 + M1;
                    const int32_t row_start_27 = add_131 + (local_t_11 * 128);
                    const int32_t vm_27 = Min(128, (add_131 + M2) - row_start_27);
                    mod_id_28_state = 2;
                    vm_28_state = vm_27;
                }
                const int32_t mod_id_28 = (int32_t)(mod_id_28_state);
                const int32_t vm_28 = (int32_t)(vm_28_state);
                mod_id_29_state = mod_id_28;
                vm_29_state = vm_28;
            }
            const int32_t mod_id_29 = (int32_t)(mod_id_29_state);
            const int32_t vm_29 = (int32_t)(vm_29_state);
            const bool cmp_73 = has_mod == 0;
            int32_t can_pair_w0_4_state = 0;
            if (cmp_73) {
                can_pair_w0_4_state = 1;
            } else {
                const bool cmp_74 = mod_id_24 == mod_id_29;
                int32_t can_pair_w0_3_state = 0;
                if (cmp_74) {
                    can_pair_w0_3_state = 1;
                } else {
                    can_pair_w0_3_state = 0;
                }
                can_pair_w0_4_state = (int32_t)(can_pair_w0_3_state);
            }
            can_pair_w0_5_state = (int32_t)(can_pair_w0_4_state);
            vm_sh1_w0_1_state = vm_29;
        } else {
            can_pair_w0_5_state = 0;
            vm_sh1_w0_1_state = 0;
        }
        const int32_t can_pair_w0_5 = (int32_t)(can_pair_w0_5_state);
        const int32_t vm_sh1_w0_1 = (int32_t)(vm_sh1_w0_1_state);
        const int32_t local_vm0_w0_1 = Min(64, Max(vm_24 - sb_sh_row, 0));
        const int32_t local_vm1_w0_1 = Min(64, Max(vm_sh1_w0_1 - sb_sh_row, 0));
        const int32_t mul_58 = gid * M_max;
        const int32_t h_base0_w0_1 = (mul_58 + m0_w0_1) * n_sh_h_chunks;
        const int32_t h_base1_w0_1 = (mul_58 + m1_w0_1) * n_sh_h_chunks;
        const bool cmp_75 = odd_sh != 0;
        int32_t local_a1_3_state = 0;
        int32_t local_b1_4_state = 0;
        int32_t nb_a1_3_state = 0;
        int32_t nb_tot1_3_state = 0;
        int32_t r_lo_a1_3_state = 0;
        int32_t r_lo_b1_4_state = 0;
        if (cmp_75) {
            const bool cmp_76 = n_sh_waves > 1;
            int32_t local_a1_2_state = 0;
            int32_t local_b1_3_state = 0;
            int32_t nb_a1_2_state = 0;
            int32_t nb_tot1_2_state = 0;
            int32_t r_lo_a1_2_state = 0;
            int32_t r_lo_b1_3_state = 0;
            if (cmp_76) {
                int32_t has_m1_10_state = 0;
                int32_t m0_idx_7_state = 0;
                int32_t m1_idx_5_state = 0;
                if (cmp_75) {
                    has_m1_10_state = 1;
                    m0_idx_7_state = 0;
                    m1_idx_5_state = 1;
                } else {
                    has_m1_10_state = 1;
                    m0_idx_7_state = 2;
                    m1_idx_5_state = 3;
                }
                const int32_t m0_idx_7 = (int32_t)(m0_idx_7_state);
                const int32_t m1_idx_5 = (int32_t)(m1_idx_5_state);
                const int32_t sh_tid_6 = sub_124 + (m0_idx_7 * G);
                const bool cmp_78 = sh_tid_6 < t0_sh;
                int32_t row_start_34_state = 0;
                int32_t vm_34_state = 0;
                if (cmp_78) {
                    const int32_t row_start_30 = sh_tid_6 * 128;
                    const int32_t vm_30 = Min(128, M0 - row_start_30);
                    row_start_34_state = row_start_30;
                    vm_34_state = vm_30;
                } else {
                    const bool cmp_79 = sh_tid_6 < (t0_sh + t1_sh);
                    int32_t row_start_33_state = 0;
                    int32_t vm_33_state = 0;
                    if (cmp_79) {
                        const int32_t local_t_12 = sh_tid_6 - t0_sh;
                        const int32_t row_start_31 = M0 + (local_t_12 * 128);
                        const int32_t vm_31 = Min(128, (M0 + M1) - row_start_31);
                        row_start_33_state = row_start_31;
                        vm_33_state = vm_31;
                    } else {
                        const int32_t local_t_13 = (sh_tid_6 - t0_sh) - t1_sh;
                        const int32_t add_138 = M0 + M1;
                        const int32_t row_start_32 = add_138 + (local_t_13 * 128);
                        const int32_t vm_32 = Min(128, (add_138 + M2) - row_start_32);
                        row_start_33_state = row_start_32;
                        vm_33_state = vm_32;
                    }
                    const int32_t row_start_33 = (int32_t)(row_start_33_state);
                    const int32_t vm_33 = (int32_t)(vm_33_state);
                    row_start_34_state = row_start_33;
                    vm_34_state = vm_33;
                }
                const int32_t row_start_34 = (int32_t)(row_start_34_state);
                const int32_t vm_34 = (int32_t)(vm_34_state);
                const int32_t r_lo_a1_1 = row_start_34 + sb_sh_row;
                const int32_t local_a1_1 = Min(64, Max(vm_34 - sb_sh_row, 0));
                const int32_t idiv_185 = local_a1_1 / 2;
                const int32_t idiv_186 = local_a1_1 % 2;
                const bool idiv_187 = idiv_186 != 0;
                const bool idiv_188 = local_a1_1 < 0;
                const bool idiv_190 = idiv_188 == false;
                const bool idiv_191 = idiv_187 && idiv_190;
                const int32_t idiv_192 = (idiv_191) ? (1) : (0);
                const int32_t nb_a1_1 = idiv_185 + idiv_192;
                int32_t local_b1_2_state = 0;
                int32_t nb_b1_2_state = 0;
                int32_t r_lo_b1_2_state = 0;
                const int32_t sh_tid_7 = sub_124 + (m1_idx_5 * G);
                const bool cmp_81 = sh_tid_7 < t0_sh;
                int32_t row_start_39_state = 0;
                int32_t vm_39_state = 0;
                if (cmp_81) {
                    const int32_t row_start_35 = sh_tid_7 * 128;
                    const int32_t vm_35 = Min(128, M0 - row_start_35);
                    row_start_39_state = row_start_35;
                    vm_39_state = vm_35;
                } else {
                    const bool cmp_82 = sh_tid_7 < (t0_sh + t1_sh);
                    int32_t row_start_38_state = 0;
                    int32_t vm_38_state = 0;
                    if (cmp_82) {
                        const int32_t local_t_14 = sh_tid_7 - t0_sh;
                        const int32_t row_start_36 = M0 + (local_t_14 * 128);
                        const int32_t vm_36 = Min(128, (M0 + M1) - row_start_36);
                        row_start_38_state = row_start_36;
                        vm_38_state = vm_36;
                    } else {
                        const int32_t local_t_15 = (sh_tid_7 - t0_sh) - t1_sh;
                        const int32_t add_143 = M0 + M1;
                        const int32_t row_start_37 = add_143 + (local_t_15 * 128);
                        const int32_t vm_37 = Min(128, (add_143 + M2) - row_start_37);
                        row_start_38_state = row_start_37;
                        vm_38_state = vm_37;
                    }
                    const int32_t row_start_38 = (int32_t)(row_start_38_state);
                    const int32_t vm_38 = (int32_t)(vm_38_state);
                    row_start_39_state = row_start_38;
                    vm_39_state = vm_38;
                }
                const int32_t row_start_39 = (int32_t)(row_start_39_state);
                const int32_t vm_39 = (int32_t)(vm_39_state);
                const int32_t r_lo_b1_1 = row_start_39 + sb_sh_row;
                const int32_t local_b1_1 = Min(64, Max(vm_39 - sb_sh_row, 0));
                const int32_t idiv_193 = local_b1_1 / 2;
                const int32_t idiv_194 = local_b1_1 % 2;
                const bool idiv_195 = idiv_194 != 0;
                const bool idiv_196 = local_b1_1 < 0;
                const bool idiv_198 = idiv_196 == false;
                const bool idiv_199 = idiv_195 && idiv_198;
                const int32_t idiv_200 = (idiv_199) ? (1) : (0);
                const int32_t nb_b1_1 = idiv_193 + idiv_200;
                local_b1_2_state = local_b1_1;
                nb_b1_2_state = nb_b1_1;
                r_lo_b1_2_state = r_lo_b1_1;
                const int32_t local_b1_2 = (int32_t)(local_b1_2_state);
                const int32_t nb_b1_2 = (int32_t)(nb_b1_2_state);
                const int32_t r_lo_b1_2 = (int32_t)(r_lo_b1_2_state);
                const int32_t nb_tot1_1 = nb_a1_1 + nb_b1_2;
                local_a1_2_state = local_a1_1;
                local_b1_3_state = local_b1_2;
                nb_a1_2_state = nb_a1_1;
                nb_tot1_2_state = nb_tot1_1;
                r_lo_a1_2_state = r_lo_a1_1;
                r_lo_b1_3_state = r_lo_b1_2;
            } else {
                local_a1_2_state = 0;
                local_b1_3_state = 0;
                nb_a1_2_state = 0;
                nb_tot1_2_state = 0;
                r_lo_a1_2_state = 0;
                r_lo_b1_3_state = 0;
            }
            const int32_t local_a1_2 = (int32_t)(local_a1_2_state);
            const int32_t local_b1_3 = (int32_t)(local_b1_3_state);
            const int32_t nb_a1_2 = (int32_t)(nb_a1_2_state);
            const int32_t nb_tot1_2 = (int32_t)(nb_tot1_2_state);
            const int32_t r_lo_a1_2 = (int32_t)(r_lo_a1_2_state);
            const int32_t r_lo_b1_3 = (int32_t)(r_lo_b1_3_state);
            local_a1_3_state = local_a1_2;
            local_b1_4_state = local_b1_3;
            nb_a1_3_state = nb_a1_2;
            nb_tot1_3_state = nb_tot1_2;
            r_lo_a1_3_state = r_lo_a1_2;
            r_lo_b1_4_state = r_lo_b1_3;
        } else {
            local_a1_3_state = 0;
            local_b1_4_state = 0;
            nb_a1_3_state = 0;
            nb_tot1_3_state = 0;
            r_lo_a1_3_state = 0;
            r_lo_b1_4_state = 0;
        }
        const int32_t local_a1_3 = (int32_t)(local_a1_3_state);
        const int32_t local_b1_4 = (int32_t)(local_b1_4_state);
        const int32_t nb_a1_3 = (int32_t)(nb_a1_3_state);
        const int32_t nb_tot1_3 = (int32_t)(nb_tot1_3_state);
        const int32_t r_lo_a1_3 = (int32_t)(r_lo_a1_3_state);
        const int32_t r_lo_b1_4 = (int32_t)(r_lo_b1_4_state);
        can_pair_w0_6_state = can_pair_w0_5;
        h_base0_w0_2_state = h_base0_w0_1;
        h_base1_w0_2_state = h_base1_w0_1;
        local_a1_4_state = local_a1_3;
        local_b1_5_state = local_b1_4;
        local_vm0_w0_2_state = local_vm0_w0_1;
        local_vm1_w0_2_state = local_vm1_w0_1;
        nb_a1_4_state = nb_a1_3;
        nb_tot1_4_state = nb_tot1_3;
        r_lo_a1_4_state = r_lo_a1_3;
        r_lo_b1_5_state = r_lo_b1_4;
    } else {
        can_pair_w0_6_state = 0;
        h_base0_w0_2_state = 0;
        h_base1_w0_2_state = 0;
        local_a1_4_state = 0;
        local_b1_5_state = 0;
        local_vm0_w0_2_state = 0;
        local_vm1_w0_2_state = 0;
        nb_a1_4_state = 0;
        nb_tot1_4_state = 0;
        r_lo_a1_4_state = 0;
        r_lo_b1_5_state = 0;
    }
    const int32_t can_pair_w0_6 = (int32_t)(can_pair_w0_6_state);
    const int32_t h_base0_w0_2 = (int32_t)(h_base0_w0_2_state);
    const int32_t h_base1_w0_2 = (int32_t)(h_base1_w0_2_state);
    const int32_t local_a1_4 = (int32_t)(local_a1_4_state);
    const int32_t local_b1_5 = (int32_t)(local_b1_5_state);
    const int32_t local_vm0_w0_2 = (int32_t)(local_vm0_w0_2_state);
    const int32_t local_vm1_w0_2 = (int32_t)(local_vm1_w0_2_state);
    const int32_t nb_a1_4 = (int32_t)(nb_a1_4_state);
    const int32_t nb_tot1_4 = (int32_t)(nb_tot1_4_state);
    const int32_t r_lo_a1_4 = (int32_t)(r_lo_a1_4_state);
    const int32_t r_lo_b1_5 = (int32_t)(r_lo_b1_5_state);
    const int32_t idiv_201 = n_route_elems / 4;
    const int32_t idiv_202 = n_route_elems % 4;
    const bool idiv_203 = idiv_202 != 0;
    const bool idiv_204 = n_route_elems < 0;
    const bool idiv_206 = idiv_204 == false;
    const bool idiv_207 = idiv_203 && idiv_206;
    const int32_t idiv_208 = (idiv_207) ? (1) : (0);
    const int32_t hist_sz = idiv_201 + idiv_208;
    int32_t gu_beat_v_5_state = 0;
    int32_t h_slot_v_13_state = h_slot_v_8;
    int32_t p0_done_6_state = 0;
    for (int32_t h_hist = 0; h_hist < H; h_hist += 1) {
        const int32_t gu_beat_v_carry = (int32_t)(gu_beat_v_5_state);
        const int32_t h_slot_v_carry_2 = (int32_t)(h_slot_v_13_state);
        const int32_t p0_done_carry = (int32_t)(p0_done_6_state);
        int32_t gu_beat_v_4_state = gu_beat_v_carry;
        int32_t h_slot_v_12_state = h_slot_v_carry_2;
        int32_t p0_done_5_state = p0_done_carry;
        for (int32_t sl_h = 0; sl_h < 4; sl_h += 1) {
            const int32_t gu_beat_v_carry_1 = (int32_t)(gu_beat_v_4_state);
            const int32_t h_slot_v_carry_3 = (int32_t)(h_slot_v_12_state);
            const int32_t p0_done_carry_1 = (int32_t)(p0_done_5_state);
            const int32_t i_lo_h = Min(sl_h * hist_sz, n_route_elems);
            const int32_t i_hi_h = Min(i_lo_h + hist_sz, n_route_elems);
            const bool cmp_83 = sl_h == 0;
            int32_t is_first_h_2_state = 0;
            if (cmp_83) {
                is_first_h_2_state = 1;
            } else {
                is_first_h_2_state = 0;
            }
            const int32_t is_first_h_2 = (int32_t)(is_first_h_2_state);
            bool choice_1_state = false;
            if (cmp_83) {
                choice_1_state = true;
            } else {
                choice_1_state = i_lo_h < i_hi_h;
            }
            const bool choice_1 = (bool)(choice_1_state);
            if (choice_1) {
                simt::launch<ascrip::simt_mx_route_hist_slice>(256, topk_indices.ptr(), local_hist.ptr(),
                    route_ub.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(h_hist), (int32_t)(E_per_h),
                    (int32_t)(Eh_pad), (int32_t)(S_topk), (int32_t)(r_s_lo), (int32_t)(i_lo_h), (int32_t)(i_hi_h),
                    (int32_t)(is_first_h_2), (int32_t)(H), (int32_t)(VH));
            }
            const bool cmp_86 = my_sh_tiles > 0;
            int32_t gu_beat_v_3_state = 0;
            int32_t h_slot_v_11_state = 0;
            int32_t p0_done_4_state = 0;
            if (cmp_86) {
                const bool cmp_87 = p0_done_carry_1 < n_sh_h_chunks;
                int32_t gu_beat_v_2_state = 0;
                int32_t h_slot_v_10_state = 0;
                int32_t p0_done_3_state = 0;
                if (cmp_87) {
                    const bool cmp_88 = (h_hist + 1) < H;
                    bool choice_2_state = false;
                    if (cmp_88) {
                        choice_2_state = true;
                    } else {
                        choice_2_state = (sl_h + 1) < 4;
                    }
                    const bool choice_2 = (bool)(choice_2_state);
                    int32_t gu_beat_v_1_state = 0;
                    int32_t h_slot_v_9_state = 0;
                    int32_t p0_done_2_state = 0;
                    if (choice_2) {
                        const bool cmp_90 = can_pair_w0_6 != 0;
                        int32_t gu_b_3_state = 0;
                        int32_t h_s_2_state = 0;
                        if (cmp_90) {
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const bool cmp_91 = local_vm0_w0_2 > 0;
                            if (cmp_91) {
                                const Tensor<bfloat16_t, Position::UB> slot_159 = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_160 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<bfloat16_t, Position::UB> sh_g = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<bfloat16_t, Position::UB> sh_u = ub_cv_g.get(gu_beat_v_carry_1)[8192];
                                const Tensor<float, Position::UB> view_257 = ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32 = ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> view_258 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_259 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g.ptr(), sh_u.ptr(), sh_g_f32.ptr(),
                                    sh_u_f32.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16.ptr(), ub_h_s0.ptr(),
                                    (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_valid.wait();
                            const bool cmp_92 = local_vm1_w0_2 > 0;
                            if (cmp_92) {
                                const Tensor<bfloat16_t, Position::UB> slot_161 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_162 = ub_h_q.get((h_slot_v_carry_3 + 1));
                                const Tensor<bfloat16_t, Position::UB> sh_g_1 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<bfloat16_t, Position::UB> sh_u_1 = ub_cv_u.get(gu_beat_v_carry_1)[8192];
                                const Tensor<float, Position::UB> view_260 = ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32_1 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> view_261 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32_1 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_262 =
                                    ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_1 =
                                    ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_1.ptr(), sh_u_1.ptr(), sh_g_f32_1.ptr(),
                                    sh_u_f32_1.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_1.ptr(), ub_h_s2.ptr(),
                                    (int32_t)(local_vm1_w0_2));
                            }
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b = gu_beat_v_carry_1 + 1;
                            WAIT_CUBE<PIPE_S>(1);
                            if (cmp_91) {
                                const Tensor<bfloat16_t, Position::UB> slot_163 = ub_cv_g.get(gu_b);
                                const Tensor<uint8_t, Position::UB> slot_164 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_165 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<bfloat16_t, Position::UB> sh_g_2 = ub_cv_g.get(gu_b);
                                const Tensor<bfloat16_t, Position::UB> sh_u_2 = ub_cv_g.get(gu_b)[8192];
                                const Tensor<float, Position::UB> view_263 = ub_cv_g.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32_2 = ub_cv_g.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> view_264 = ub_cv_g.get(gu_b).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32_2 = ub_cv_g.get(gu_b).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_265 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_2 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_2.ptr(), sh_u_2.ptr(), sh_g_f32_2.ptr(),
                                    sh_u_f32_2.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_2.ptr(), ub_h_s1.ptr(),
                                    (int32_t)(local_vm0_w0_2));
                                const Tensor<uint8_t, Position::UB> view_266 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint32_t, Position::UB> view_267 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_268 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_268.ptr(), (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_ready.set();
                            if (cmp_92) {
                                const Tensor<bfloat16_t, Position::UB> slot_166 = ub_cv_u.get(gu_b);
                                const int32_t add_150 = h_slot_v_carry_3 + 1;
                                const Tensor<uint8_t, Position::UB> slot_167 = ub_h_q.get(add_150);
                                const Tensor<uint8_t, Position::UB> slot_168 = ub_h_sp.get(add_150);
                                const Tensor<bfloat16_t, Position::UB> sh_g_3 = ub_cv_u.get(gu_b);
                                const Tensor<bfloat16_t, Position::UB> sh_u_3 = ub_cv_u.get(gu_b)[8192];
                                const Tensor<float, Position::UB> view_269 = ub_cv_u.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32_3 = ub_cv_u.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> view_270 = ub_cv_u.get(gu_b).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32_3 = ub_cv_u.get(gu_b).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_271 = ub_h_q.get(add_150).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_3 = ub_h_q.get(add_150).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_3.ptr(), sh_u_3.ptr(), sh_g_f32_3.ptr(),
                                    sh_u_f32_3.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_3.ptr(), ub_h_s3.ptr(),
                                    (int32_t)(local_vm1_w0_2));
                                const Tensor<uint8_t, Position::UB> view_272 = ub_h_sp.get(add_150);
                                const Tensor<uint32_t, Position::UB> view_273 = ub_h_sp.get(add_150).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_274 = ub_h_sp.get(add_150).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_274.ptr(), (int32_t)(local_vm1_w0_2));
                            }
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b_1 = gu_b + 1;
                            ev_h_ready.wait();
                            if (cmp_91) {
                                const Tensor<uint8_t, Position::UB> slot_169 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_170 = ub_h_sp.get(h_slot_v_carry_3);
                                const int32_t add_152 = h_base0_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_275 = sh_h_ws[((add_152 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_276 = ub_h_q.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_275, view_276, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_277 = sh_scale_ws[((add_152 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_278 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_279 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_280 = ub_h_sp.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_277, view_280, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                            }
                            ev_h_valid.set();
                            ev_h_ready.wait();
                            if (cmp_92) {
                                const int32_t add_155 = h_slot_v_carry_3 + 1;
                                const Tensor<uint8_t, Position::UB> slot_171 = ub_h_q.get(add_155);
                                const Tensor<uint8_t, Position::UB> slot_172 = ub_h_sp.get(add_155);
                                const int32_t add_157 = h_base1_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_281 = sh_h_ws[((add_157 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_282 = ub_h_q.get(add_155);
                                ub_to_gm_pad(view_281, view_282, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_283 = sh_scale_ws[((add_157 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_284 = ub_h_sp.get(add_155);
                                const Tensor<uint8_t, Position::UB> view_285 = ub_h_sp.get(add_155);
                                const Tensor<uint8_t, Position::UB> view_286 = ub_h_sp.get(add_155);
                                ub_to_gm_pad(view_283, view_286, 1, local_vm1_w0_2 * 8, 0, 0, 4);
                            }
                            ev_h_valid.set();
                            const int32_t h_s = h_slot_v_carry_3 + 2;
                            gu_b_3_state = gu_b_1;
                            h_s_2_state = h_s;
                        } else {
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const bool cmp_97 = local_vm0_w0_2 > 0;
                            if (cmp_97) {
                                const Tensor<bfloat16_t, Position::UB> slot_173 = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_174 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<bfloat16_t, Position::UB> sh_g_4 = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<bfloat16_t, Position::UB> sh_u_4 = ub_cv_g.get(gu_beat_v_carry_1)[8192];
                                const Tensor<float, Position::UB> view_287 = ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32_4 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> view_288 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32_4 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_289 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_4 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_4.ptr(), sh_u_4.ptr(), sh_g_f32_4.ptr(),
                                    sh_u_f32_4.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_4.ptr(), ub_h_s0.ptr(),
                                    (int32_t)(local_vm0_w0_2));
                                const Tensor<bfloat16_t, Position::UB> slot_175 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_176 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_177 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<bfloat16_t, Position::UB> sh_g_5 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<bfloat16_t, Position::UB> sh_u_5 = ub_cv_u.get(gu_beat_v_carry_1)[8192];
                                const Tensor<float, Position::UB> view_290 = ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_g_f32_5 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> view_291 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<float, Position::UB> sh_u_f32_5 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096];
                                const Tensor<uint16_t, Position::UB> view_292 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_5 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_5.ptr(), sh_u_5.ptr(), sh_g_f32_5.ptr(),
                                    sh_u_f32_5.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_5.ptr(), ub_h_s1.ptr(),
                                    (int32_t)(local_vm0_w0_2));
                                const Tensor<uint8_t, Position::UB> view_293 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint32_t, Position::UB> view_294 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_295 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_295.ptr(), (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b_2 = gu_beat_v_carry_1 + 1;
                            ev_h_ready.wait();
                            if (cmp_97) {
                                const Tensor<uint8_t, Position::UB> slot_178 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_179 = ub_h_sp.get(h_slot_v_carry_3);
                                const int32_t add_160 = h_base0_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_296 = sh_h_ws[((add_160 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_297 = ub_h_q.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_296, view_297, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_298 = sh_scale_ws[((add_160 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_299 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_300 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_301 = ub_h_sp.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_298, view_301, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                            }
                            ev_h_valid.set();
                            const int32_t h_s_1 = h_slot_v_carry_3 + 1;
                            gu_b_3_state = gu_b_2;
                            h_s_2_state = h_s_1;
                        }
                        const int32_t gu_b_3 = (int32_t)(gu_b_3_state);
                        const int32_t h_s_2 = (int32_t)(h_s_2_state);
                        const int32_t p0_done_1 = p0_done_carry_1 + 1;
                        gu_beat_v_1_state = gu_b_3;
                        h_slot_v_9_state = h_s_2;
                        p0_done_2_state = p0_done_1;
                    } else {
                        gu_beat_v_1_state = gu_beat_v_carry_1;
                        h_slot_v_9_state = h_slot_v_carry_3;
                        p0_done_2_state = p0_done_carry_1;
                    }
                    const int32_t gu_beat_v_1 = (int32_t)(gu_beat_v_1_state);
                    const int32_t h_slot_v_9 = (int32_t)(h_slot_v_9_state);
                    const int32_t p0_done_2 = (int32_t)(p0_done_2_state);
                    gu_beat_v_2_state = gu_beat_v_1;
                    h_slot_v_10_state = h_slot_v_9;
                    p0_done_3_state = p0_done_2;
                } else {
                    gu_beat_v_2_state = gu_beat_v_carry_1;
                    h_slot_v_10_state = h_slot_v_carry_3;
                    p0_done_3_state = p0_done_carry_1;
                }
                const int32_t gu_beat_v_2 = (int32_t)(gu_beat_v_2_state);
                const int32_t h_slot_v_10 = (int32_t)(h_slot_v_10_state);
                const int32_t p0_done_3 = (int32_t)(p0_done_3_state);
                gu_beat_v_3_state = gu_beat_v_2;
                h_slot_v_11_state = h_slot_v_10;
                p0_done_4_state = p0_done_3;
            } else {
                gu_beat_v_3_state = gu_beat_v_carry_1;
                h_slot_v_11_state = h_slot_v_carry_3;
                p0_done_4_state = p0_done_carry_1;
            }
            const int32_t gu_beat_v_3 = (int32_t)(gu_beat_v_3_state);
            const int32_t h_slot_v_11 = (int32_t)(h_slot_v_11_state);
            const int32_t p0_done_4 = (int32_t)(p0_done_4_state);
            gu_beat_v_4_state = gu_beat_v_3;
            h_slot_v_12_state = h_slot_v_11;
            p0_done_5_state = p0_done_4;
        }
        const int32_t gu_beat_v_4 = (int32_t)(gu_beat_v_4_state);
        const int32_t h_slot_v_12 = (int32_t)(h_slot_v_12_state);
        const int32_t p0_done_5 = (int32_t)(p0_done_5_state);
        gu_beat_v_5_state = gu_beat_v_4;
        h_slot_v_13_state = h_slot_v_12;
        p0_done_6_state = p0_done_5;
    }
    const int32_t gu_beat_v_5 = (int32_t)(gu_beat_v_5_state);
    const int32_t h_slot_v_13 = (int32_t)(h_slot_v_13_state);
    const int32_t p0_done_6 = (int32_t)(p0_done_6_state);
    ALLVEC_READY<PIPE_V>(4);
    const bool cmp_99 = my_sh_tiles > 0;
    int32_t gu_beat_v_9_state = 0;
    int32_t h_slot_v_17_state = 0;
    int32_t p0_done_11_state = 0;
    int32_t q_w1_done_5_state = 0;
    int32_t scat_step_3_state = 0;
    int32_t w1_sent_7_state = 0;
    int32_t xf_done_8_state = 0;
    if (cmp_99) {
        const bool cmp_100 = odd_sh != 0;
        int32_t gu_beat_v_8_state = 0;
        int32_t h_slot_v_16_state = 0;
        int32_t p0_done_10_state = 0;
        int32_t q_w1_done_4_state = 0;
        int32_t scat_step_2_state = 0;
        int32_t w1_sent_6_state = 0;
        int32_t xf_done_7_state = 0;
        if (cmp_100) {
            int32_t gu_beat_v_7_state = gu_beat_v_5;
            int32_t h_slot_v_15_state = h_slot_v_13;
            int32_t p0_done_9_state = p0_done_6;
            int32_t q_w1_done_3_state = 0;
            int32_t scat_step_1_state = 0;
            int32_t w1_sent_5_state = 0;
            int32_t xf_done_6_state = 0;
            for (int32_t _pre = 0; _pre < 4; _pre += 1) {
                const int32_t gu_beat_v_carry_2 = (int32_t)(gu_beat_v_7_state);
                const int32_t h_slot_v_carry_4 = (int32_t)(h_slot_v_15_state);
                const int32_t p0_done_carry_2 = (int32_t)(p0_done_9_state);
                const int32_t q_w1_done_carry = (int32_t)(q_w1_done_3_state);
                const int32_t w1_sent_carry = (int32_t)(w1_sent_5_state);
                const int32_t xf_done_carry = (int32_t)(xf_done_6_state);
                const bool cmp_101 = p0_done_carry_2 < n_sh_h_chunks;
                int32_t gu_beat_v_6_state = 0;
                int32_t h_slot_v_14_state = 0;
                int32_t p0_done_8_state = 0;
                if (cmp_101) {
                    const bool cmp_102 = can_pair_w0_6 != 0;
                    int32_t gu_b_7_state = 0;
                    int32_t h_s_5_state = 0;
                    if (cmp_102) {
                        WAIT_CUBE<PIPE_S>(1);
                        ev_h_valid.wait();
                        const bool cmp_103 = local_vm0_w0_2 > 0;
                        if (cmp_103) {
                            const Tensor<bfloat16_t, Position::UB> slot_180 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_181 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> sh_g_6 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<bfloat16_t, Position::UB> sh_u_6 = ub_cv_g.get(gu_beat_v_carry_2)[8192];
                            const Tensor<float, Position::UB> view_302 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_6 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> view_303 =
                                ub_cv_g.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_6 =
                                ub_cv_g.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_304 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_6 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_6.ptr(), sh_u_6.ptr(), sh_g_f32_6.ptr(),
                                sh_u_f32_6.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_6.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_valid.wait();
                        const bool cmp_104 = local_vm1_w0_2 > 0;
                        if (cmp_104) {
                            const Tensor<bfloat16_t, Position::UB> slot_182 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_183 = ub_h_q.get((h_slot_v_carry_4 + 1));
                            const Tensor<bfloat16_t, Position::UB> sh_g_7 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<bfloat16_t, Position::UB> sh_u_7 = ub_cv_u.get(gu_beat_v_carry_2)[8192];
                            const Tensor<float, Position::UB> view_305 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_7 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> view_306 =
                                ub_cv_u.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_7 =
                                ub_cv_u.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_307 =
                                ub_h_q.get((h_slot_v_carry_4 + 1)).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_7 =
                                ub_h_q.get((h_slot_v_carry_4 + 1)).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_7.ptr(), sh_u_7.ptr(), sh_g_f32_7.ptr(),
                                sh_u_f32_7.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_7.ptr(), ub_h_s2.ptr(),
                                (int32_t)(local_vm1_w0_2));
                        }
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_4 = gu_beat_v_carry_2 + 1;
                        WAIT_CUBE<PIPE_S>(1);
                        if (cmp_103) {
                            const Tensor<bfloat16_t, Position::UB> slot_184 = ub_cv_g.get(gu_b_4);
                            const Tensor<uint8_t, Position::UB> slot_185 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_186 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> sh_g_8 = ub_cv_g.get(gu_b_4);
                            const Tensor<bfloat16_t, Position::UB> sh_u_8 = ub_cv_g.get(gu_b_4)[8192];
                            const Tensor<float, Position::UB> view_308 = ub_cv_g.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_8 = ub_cv_g.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> view_309 = ub_cv_g.get(gu_b_4).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_8 = ub_cv_g.get(gu_b_4).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_310 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_8 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_8.ptr(), sh_u_8.ptr(), sh_g_f32_8.ptr(),
                                sh_u_f32_8.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_8.ptr(), ub_h_s1.ptr(),
                                (int32_t)(local_vm0_w0_2));
                            const Tensor<uint8_t, Position::UB> view_311 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint32_t, Position::UB> view_312 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_313 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_313.ptr(), (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_ready.set();
                        if (cmp_104) {
                            const Tensor<bfloat16_t, Position::UB> slot_187 = ub_cv_u.get(gu_b_4);
                            const int32_t add_164 = h_slot_v_carry_4 + 1;
                            const Tensor<uint8_t, Position::UB> slot_188 = ub_h_q.get(add_164);
                            const Tensor<uint8_t, Position::UB> slot_189 = ub_h_sp.get(add_164);
                            const Tensor<bfloat16_t, Position::UB> sh_g_9 = ub_cv_u.get(gu_b_4);
                            const Tensor<bfloat16_t, Position::UB> sh_u_9 = ub_cv_u.get(gu_b_4)[8192];
                            const Tensor<float, Position::UB> view_314 = ub_cv_u.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_9 = ub_cv_u.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> view_315 = ub_cv_u.get(gu_b_4).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_9 = ub_cv_u.get(gu_b_4).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_316 = ub_h_q.get(add_164).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_9 = ub_h_q.get(add_164).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_9.ptr(), sh_u_9.ptr(), sh_g_f32_9.ptr(),
                                sh_u_f32_9.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_9.ptr(), ub_h_s3.ptr(),
                                (int32_t)(local_vm1_w0_2));
                            const Tensor<uint8_t, Position::UB> view_317 = ub_h_sp.get(add_164);
                            const Tensor<uint32_t, Position::UB> view_318 = ub_h_sp.get(add_164).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_319 = ub_h_sp.get(add_164).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_319.ptr(), (int32_t)(local_vm1_w0_2));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_5 = gu_b_4 + 1;
                        ev_h_ready.wait();
                        if (cmp_103) {
                            const Tensor<uint8_t, Position::UB> slot_190 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_191 = ub_h_sp.get(h_slot_v_carry_4);
                            const int32_t add_166 = h_base0_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_320 = sh_h_ws[((add_166 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_321 = ub_h_q.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_320, view_321, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_322 = sh_scale_ws[((add_166 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_323 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_324 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_325 = ub_h_sp.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_322, view_325, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        ev_h_ready.wait();
                        if (cmp_104) {
                            const int32_t add_169 = h_slot_v_carry_4 + 1;
                            const Tensor<uint8_t, Position::UB> slot_192 = ub_h_q.get(add_169);
                            const Tensor<uint8_t, Position::UB> slot_193 = ub_h_sp.get(add_169);
                            const int32_t add_171 = h_base1_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_326 = sh_h_ws[((add_171 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_327 = ub_h_q.get(add_169);
                            ub_to_gm_pad(view_326, view_327, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_328 = sh_scale_ws[((add_171 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_329 = ub_h_sp.get(add_169);
                            const Tensor<uint8_t, Position::UB> view_330 = ub_h_sp.get(add_169);
                            const Tensor<uint8_t, Position::UB> view_331 = ub_h_sp.get(add_169);
                            ub_to_gm_pad(view_328, view_331, 1, local_vm1_w0_2 * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        const int32_t h_s_3 = h_slot_v_carry_4 + 2;
                        gu_b_7_state = gu_b_5;
                        h_s_5_state = h_s_3;
                    } else {
                        WAIT_CUBE<PIPE_S>(1);
                        ev_h_valid.wait();
                        const bool cmp_109 = local_vm0_w0_2 > 0;
                        if (cmp_109) {
                            const Tensor<bfloat16_t, Position::UB> slot_194 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_195 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> sh_g_10 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<bfloat16_t, Position::UB> sh_u_10 = ub_cv_g.get(gu_beat_v_carry_2)[8192];
                            const Tensor<float, Position::UB> view_332 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_10 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> view_333 =
                                ub_cv_g.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_10 =
                                ub_cv_g.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_334 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_10 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_10.ptr(), sh_u_10.ptr(), sh_g_f32_10.ptr(),
                                sh_u_f32_10.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_10.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm0_w0_2));
                            const Tensor<bfloat16_t, Position::UB> slot_196 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_197 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_198 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> sh_g_11 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<bfloat16_t, Position::UB> sh_u_11 = ub_cv_u.get(gu_beat_v_carry_2)[8192];
                            const Tensor<float, Position::UB> view_335 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_11 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> view_336 =
                                ub_cv_u.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_11 =
                                ub_cv_u.get(gu_beat_v_carry_2).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_337 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_11 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_11.ptr(), sh_u_11.ptr(), sh_g_f32_11.ptr(),
                                sh_u_f32_11.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_11.ptr(), ub_h_s1.ptr(),
                                (int32_t)(local_vm0_w0_2));
                            const Tensor<uint8_t, Position::UB> view_338 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint32_t, Position::UB> view_339 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_340 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_340.ptr(), (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_6 = gu_beat_v_carry_2 + 1;
                        ev_h_ready.wait();
                        if (cmp_109) {
                            const Tensor<uint8_t, Position::UB> slot_199 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_200 = ub_h_sp.get(h_slot_v_carry_4);
                            const int32_t add_174 = h_base0_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_341 = sh_h_ws[((add_174 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_342 = ub_h_q.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_341, view_342, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_343 = sh_scale_ws[((add_174 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_344 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_345 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_346 = ub_h_sp.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_343, view_346, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        const int32_t h_s_4 = h_slot_v_carry_4 + 1;
                        gu_b_7_state = gu_b_6;
                        h_s_5_state = h_s_4;
                    }
                    const int32_t gu_b_7 = (int32_t)(gu_b_7_state);
                    const int32_t h_s_5 = (int32_t)(h_s_5_state);
                    const int32_t p0_done_7 = p0_done_carry_2 + 1;
                    gu_beat_v_6_state = gu_b_7;
                    h_slot_v_14_state = h_s_5;
                    p0_done_8_state = p0_done_7;
                } else {
                    gu_beat_v_6_state = gu_beat_v_carry_2;
                    h_slot_v_14_state = h_slot_v_carry_4;
                    p0_done_8_state = p0_done_carry_2;
                }
                const int32_t gu_beat_v_6 = (int32_t)(gu_beat_v_6_state);
                const int32_t h_slot_v_14 = (int32_t)(h_slot_v_14_state);
                const int32_t p0_done_8 = (int32_t)(p0_done_8_state);
                const bool cmp_111 = n_sh_waves > 1;
                int32_t q_w1_done_2_state = 0;
                int32_t w1_sent_4_state = 0;
                int32_t xf_done_5_state = 0;
                if (cmp_111) {
                    const bool cmp_112 = q_w1_done_carry < nb_tot1_4;
                    int32_t q_w1_done_1_state = 0;
                    int32_t xf_done_4_state = 0;
                    if (cmp_112) {
                        int32_t q_done_1_state = 0;
                        int32_t xf_done_3_state = 0;
                        if (cmp_112) {
                            const int32_t n_step = Min(16, nb_tot1_4 - q_w1_done_carry);
                            for (int32_t bi_step = 0; bi_step < n_step; bi_step += 1) {
                                const int32_t bi = q_w1_done_carry + bi_step;
                                const bool cmp_114 = bi < nb_a1_4;
                                int32_t r_cur_3_state = 0;
                                int32_t rn_4_state = 0;
                                if (cmp_114) {
                                    const int32_t r_off = bi * 2;
                                    const int32_t r_cur_1 = r_lo_a1_4 + r_off;
                                    const int32_t rn_2 = Min(2, local_a1_4 - r_off);
                                    r_cur_3_state = r_cur_1;
                                    rn_4_state = rn_2;
                                } else {
                                    const int32_t r_off_1 = (bi - nb_a1_4) * 2;
                                    const int32_t r_cur_2 = r_lo_b1_5 + r_off_1;
                                    const int32_t rn_3 = Min(2, local_b1_5 - r_off_1);
                                    r_cur_3_state = r_cur_2;
                                    rn_4_state = rn_3;
                                }
                                const int32_t r_cur_3 = (int32_t)(r_cur_3_state);
                                const int32_t rn_4 = (int32_t)(rn_4_state);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_201 = ub_work.slot[1];
                                const Tensor<bfloat16_t, Position::UB> view_347 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_348 = x_shared[(r_cur_3 * 6144)];
                                const int32_t mul_79 = rn_4 * 6144;
                                gm_to_ub_pad(view_347, view_348, 1, mul_79 * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_202 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                    slot_202.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_4 * 24));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_349 = x_shared_e4m3[(r_cur_3 * 6144)];
                                ub_to_gm_pad(view_349, shq_out_u8, 1, mul_79, 0, 0);
                                const GMTensor<uint8_t> view_350 = x_shared_scale[(r_cur_3 * 192)];
                                ub_to_gm_pad(view_350, shq_sc_2x192, 1, rn_4 * 192, 0, 0);
                                ev_hs_valid.set();
                            }
                            q_done_1_state = q_w1_done_carry + n_step;
                            xf_done_3_state = xf_done_carry;
                        } else {
                            const bool cmp_115 = xf_done_carry < n_xf_b;
                            int32_t xf_done_2_state = 0;
                            if (cmp_115) {
                                const int32_t n_xstep = Min(0, n_xf_b - xf_done_carry);
                                for (int32_t xi_step = 0; xi_step < n_xstep; xi_step += 1) {
                                    const int32_t xi = xf_done_carry + xi_step;
                                    const int32_t r0_1 = xf_r_lo + (xi * 24);
                                    const int32_t rn_5 = Min(24, xf_r_hi - r0_1);
                                    ev_s0_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_203 = ub_work.slot[1];
                                    const GMTensor<bfloat16_t> view_351 = x_flat[(r0_1 * 512)];
                                    gm_to_ub_pad(slot_203, view_351, 1, (rn_5 * 512) * 2, 0, 0, false, 0, 4);
                                    ev_s0_ready.set();
                                    ev_s0_ready.wait();
                                    ev_hs_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_204 = ub_work.slot[1];
                                    ascrip::vf_mx_quant_bf16_to_mx4_288(
                                        slot_204.ptr(), xf_mx4_ub.ptr(), (int32_t)(rn_5));
                                    ev_s0_valid.set();
                                    ev_hs_ready.set();
                                    ev_hs_ready.wait();
                                    const GMTensor<uint8_t> view_352 = x_flat_mx4[(r0_1 * 288)];
                                    ub_to_gm_pad(view_352, xf_mx4_ub, 1, rn_5 * 288, 0, 0);
                                    ev_hs_valid.set();
                                }
                                xf_done_2_state = xf_done_carry + n_xstep;
                            } else {
                                xf_done_2_state = xf_done_carry;
                            }
                            const int32_t xf_done_2 = (int32_t)(xf_done_2_state);
                            q_done_1_state = q_w1_done_carry;
                            xf_done_3_state = xf_done_2;
                        }
                        const int32_t q_done_1 = (int32_t)(q_done_1_state);
                        const int32_t xf_done_3 = (int32_t)(xf_done_3_state);
                        q_w1_done_1_state = q_done_1;
                        xf_done_4_state = xf_done_3;
                    } else {
                        q_w1_done_1_state = q_w1_done_carry;
                        xf_done_4_state = xf_done_carry;
                    }
                    const int32_t q_w1_done_1 = (int32_t)(q_w1_done_1_state);
                    const int32_t xf_done_4 = (int32_t)(xf_done_4_state);
                    const bool cmp_116 = w1_sent_carry == 0;
                    int32_t w1_sent_3_state = 0;
                    if (cmp_116) {
                        const bool cmp_117 = q_w1_done_1 >= nb_tot1_4;
                        int32_t w1_sent_2_state = 0;
                        if (cmp_117) {
                            VEC_READY<PIPE_MTE3>(8);
                            w1_sent_2_state = 1;
                        } else {
                            w1_sent_2_state = w1_sent_carry;
                        }
                        w1_sent_3_state = (int32_t)(w1_sent_2_state);
                    } else {
                        w1_sent_3_state = w1_sent_carry;
                    }
                    const int32_t w1_sent_3 = (int32_t)(w1_sent_3_state);
                    q_w1_done_2_state = q_w1_done_1;
                    w1_sent_4_state = w1_sent_3;
                    xf_done_5_state = xf_done_4;
                } else {
                    q_w1_done_2_state = q_w1_done_carry;
                    w1_sent_4_state = w1_sent_carry;
                    xf_done_5_state = xf_done_carry;
                }
                const int32_t q_w1_done_2 = (int32_t)(q_w1_done_2_state);
                const int32_t w1_sent_4 = (int32_t)(w1_sent_4_state);
                const int32_t xf_done_5 = (int32_t)(xf_done_5_state);
                gu_beat_v_7_state = gu_beat_v_6;
                h_slot_v_15_state = h_slot_v_14;
                p0_done_9_state = p0_done_8;
                q_w1_done_3_state = q_w1_done_2;
                scat_step_1_state = 0;
                w1_sent_5_state = w1_sent_4;
                xf_done_6_state = xf_done_5;
            }
            const int32_t gu_beat_v_7 = (int32_t)(gu_beat_v_7_state);
            const int32_t h_slot_v_15 = (int32_t)(h_slot_v_15_state);
            const int32_t p0_done_9 = (int32_t)(p0_done_9_state);
            const int32_t q_w1_done_3 = (int32_t)(q_w1_done_3_state);
            const int32_t w1_sent_5 = (int32_t)(w1_sent_5_state);
            const int32_t xf_done_6 = (int32_t)(xf_done_6_state);
            gu_beat_v_8_state = gu_beat_v_7;
            h_slot_v_16_state = h_slot_v_15;
            p0_done_10_state = p0_done_9;
            q_w1_done_4_state = q_w1_done_3;
            scat_step_2_state = 0;
            w1_sent_6_state = w1_sent_5;
            xf_done_7_state = xf_done_6;
        } else {
            gu_beat_v_8_state = gu_beat_v_5;
            h_slot_v_16_state = h_slot_v_13;
            p0_done_10_state = p0_done_6;
            q_w1_done_4_state = 0;
            scat_step_2_state = 0;
            w1_sent_6_state = 0;
            xf_done_7_state = 0;
        }
        const int32_t gu_beat_v_8 = (int32_t)(gu_beat_v_8_state);
        const int32_t h_slot_v_16 = (int32_t)(h_slot_v_16_state);
        const int32_t p0_done_10 = (int32_t)(p0_done_10_state);
        const int32_t q_w1_done_4 = (int32_t)(q_w1_done_4_state);
        const int32_t w1_sent_6 = (int32_t)(w1_sent_6_state);
        const int32_t xf_done_7 = (int32_t)(xf_done_7_state);
        gu_beat_v_9_state = gu_beat_v_8;
        h_slot_v_17_state = h_slot_v_16;
        p0_done_11_state = p0_done_10;
        q_w1_done_5_state = q_w1_done_4;
        scat_step_3_state = 0;
        w1_sent_7_state = w1_sent_6;
        xf_done_8_state = xf_done_7;
    } else {
        gu_beat_v_9_state = gu_beat_v_5;
        h_slot_v_17_state = h_slot_v_13;
        p0_done_11_state = p0_done_6;
        q_w1_done_5_state = 0;
        scat_step_3_state = 0;
        w1_sent_7_state = 0;
        xf_done_8_state = 0;
    }
    const int32_t gu_beat_v_9 = (int32_t)(gu_beat_v_9_state);
    const int32_t h_slot_v_17 = (int32_t)(h_slot_v_17_state);
    const int32_t p0_done_11 = (int32_t)(p0_done_11_state);
    const int32_t q_w1_done_5 = (int32_t)(q_w1_done_5_state);
    const int32_t w1_sent_7 = (int32_t)(w1_sent_7_state);
    const int32_t xf_done_8 = (int32_t)(xf_done_8_state);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    simt::launch<ascrip::simt_mx_route_scan1>(64, local_hist.ptr(), core_base.ptr(), expert_counts.ptr(),
        (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(VH));
    ALLVEC_READY<PIPE_V>(5);
    ALLVEC_WAIT<PIPE_S>(5);
    const bool cmp_118 = my_sh_tiles > 0;
    int32_t gu_beat_v_11_state = 0;
    int32_t h_slot_v_19_state = 0;
    int32_t p0_done_14_state = 0;
    if (cmp_118) {
        const bool cmp_119 = p0_done_11 < n_sh_h_chunks;
        int32_t gu_beat_v_10_state = 0;
        int32_t h_slot_v_18_state = 0;
        int32_t p0_done_13_state = 0;
        if (cmp_119) {
            const bool cmp_120 = can_pair_w0_6 != 0;
            int32_t gu_b_11_state = 0;
            int32_t h_s_8_state = 0;
            if (cmp_120) {
                WAIT_CUBE<PIPE_S>(1);
                ev_h_valid.wait();
                const bool cmp_121 = local_vm0_w0_2 > 0;
                if (cmp_121) {
                    const Tensor<bfloat16_t, Position::UB> slot_205 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_206 = ub_h_q.get(h_slot_v_17);
                    const Tensor<bfloat16_t, Position::UB> sh_g_12 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<bfloat16_t, Position::UB> sh_u_12 = ub_cv_g.get(gu_beat_v_9)[8192];
                    const Tensor<float, Position::UB> view_353 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_12 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> view_354 = ub_cv_g.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_12 = ub_cv_g.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_355 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_12 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_12.ptr(), sh_u_12.ptr(), sh_g_f32_12.ptr(),
                        sh_u_f32_12.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_12.ptr(), ub_h_s0.ptr(),
                        (int32_t)(local_vm0_w0_2));
                }
                ev_h_valid.wait();
                const bool cmp_122 = local_vm1_w0_2 > 0;
                if (cmp_122) {
                    const Tensor<bfloat16_t, Position::UB> slot_207 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_208 = ub_h_q.get((h_slot_v_17 + 1));
                    const Tensor<bfloat16_t, Position::UB> sh_g_13 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<bfloat16_t, Position::UB> sh_u_13 = ub_cv_u.get(gu_beat_v_9)[8192];
                    const Tensor<float, Position::UB> view_356 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_13 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> view_357 = ub_cv_u.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_13 = ub_cv_u.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_358 = ub_h_q.get((h_slot_v_17 + 1)).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_13 = ub_h_q.get((h_slot_v_17 + 1)).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_13.ptr(), sh_u_13.ptr(), sh_g_f32_13.ptr(),
                        sh_u_f32_13.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_13.ptr(), ub_h_s2.ptr(),
                        (int32_t)(local_vm1_w0_2));
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_8 = gu_beat_v_9 + 1;
                WAIT_CUBE<PIPE_S>(1);
                if (cmp_121) {
                    const Tensor<bfloat16_t, Position::UB> slot_209 = ub_cv_g.get(gu_b_8);
                    const Tensor<uint8_t, Position::UB> slot_210 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_211 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<bfloat16_t, Position::UB> sh_g_14 = ub_cv_g.get(gu_b_8);
                    const Tensor<bfloat16_t, Position::UB> sh_u_14 = ub_cv_g.get(gu_b_8)[8192];
                    const Tensor<float, Position::UB> view_359 = ub_cv_g.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_14 = ub_cv_g.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> view_360 = ub_cv_g.get(gu_b_8).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_14 = ub_cv_g.get(gu_b_8).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_361 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_14 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_14.ptr(), sh_u_14.ptr(), sh_g_f32_14.ptr(),
                        sh_u_f32_14.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_14.ptr(), ub_h_s1.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<uint8_t, Position::UB> view_362 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint32_t, Position::UB> view_363 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_364 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_364.ptr(), (int32_t)(local_vm0_w0_2));
                }
                ev_h_ready.set();
                if (cmp_122) {
                    const Tensor<bfloat16_t, Position::UB> slot_212 = ub_cv_u.get(gu_b_8);
                    const int32_t add_183 = h_slot_v_17 + 1;
                    const Tensor<uint8_t, Position::UB> slot_213 = ub_h_q.get(add_183);
                    const Tensor<uint8_t, Position::UB> slot_214 = ub_h_sp.get(add_183);
                    const Tensor<bfloat16_t, Position::UB> sh_g_15 = ub_cv_u.get(gu_b_8);
                    const Tensor<bfloat16_t, Position::UB> sh_u_15 = ub_cv_u.get(gu_b_8)[8192];
                    const Tensor<float, Position::UB> view_365 = ub_cv_u.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_15 = ub_cv_u.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> view_366 = ub_cv_u.get(gu_b_8).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_15 = ub_cv_u.get(gu_b_8).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_367 = ub_h_q.get(add_183).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_15 = ub_h_q.get(add_183).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_15.ptr(), sh_u_15.ptr(), sh_g_f32_15.ptr(),
                        sh_u_f32_15.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_15.ptr(), ub_h_s3.ptr(),
                        (int32_t)(local_vm1_w0_2));
                    const Tensor<uint8_t, Position::UB> view_368 = ub_h_sp.get(add_183);
                    const Tensor<uint32_t, Position::UB> view_369 = ub_h_sp.get(add_183).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_370 = ub_h_sp.get(add_183).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_370.ptr(), (int32_t)(local_vm1_w0_2));
                }
                ev_h_ready.set();
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_9 = gu_b_8 + 1;
                ev_h_ready.wait();
                if (cmp_121) {
                    const Tensor<uint8_t, Position::UB> slot_215 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_216 = ub_h_sp.get(h_slot_v_17);
                    const int32_t add_185 = h_base0_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_371 = sh_h_ws[((add_185 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_372 = ub_h_q.get(h_slot_v_17);
                    ub_to_gm_pad(view_371, view_372, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_373 = sh_scale_ws[((add_185 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_374 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_375 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_376 = ub_h_sp.get(h_slot_v_17);
                    ub_to_gm_pad(view_373, view_376, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                }
                ev_h_valid.set();
                ev_h_ready.wait();
                if (cmp_122) {
                    const int32_t add_188 = h_slot_v_17 + 1;
                    const Tensor<uint8_t, Position::UB> slot_217 = ub_h_q.get(add_188);
                    const Tensor<uint8_t, Position::UB> slot_218 = ub_h_sp.get(add_188);
                    const int32_t add_190 = h_base1_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_377 = sh_h_ws[((add_190 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_378 = ub_h_q.get(add_188);
                    ub_to_gm_pad(view_377, view_378, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_379 = sh_scale_ws[((add_190 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_380 = ub_h_sp.get(add_188);
                    const Tensor<uint8_t, Position::UB> view_381 = ub_h_sp.get(add_188);
                    const Tensor<uint8_t, Position::UB> view_382 = ub_h_sp.get(add_188);
                    ub_to_gm_pad(view_379, view_382, 1, local_vm1_w0_2 * 8, 0, 0, 4);
                }
                ev_h_valid.set();
                const int32_t h_s_6 = h_slot_v_17 + 2;
                gu_b_11_state = gu_b_9;
                h_s_8_state = h_s_6;
            } else {
                WAIT_CUBE<PIPE_S>(1);
                ev_h_valid.wait();
                const bool cmp_127 = local_vm0_w0_2 > 0;
                if (cmp_127) {
                    const Tensor<bfloat16_t, Position::UB> slot_219 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_220 = ub_h_q.get(h_slot_v_17);
                    const Tensor<bfloat16_t, Position::UB> sh_g_16 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<bfloat16_t, Position::UB> sh_u_16 = ub_cv_g.get(gu_beat_v_9)[8192];
                    const Tensor<float, Position::UB> view_383 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_16 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> view_384 = ub_cv_g.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_16 = ub_cv_g.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_385 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_16 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_16.ptr(), sh_u_16.ptr(), sh_g_f32_16.ptr(),
                        sh_u_f32_16.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_16.ptr(), ub_h_s0.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<bfloat16_t, Position::UB> slot_221 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_222 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_223 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<bfloat16_t, Position::UB> sh_g_17 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<bfloat16_t, Position::UB> sh_u_17 = ub_cv_u.get(gu_beat_v_9)[8192];
                    const Tensor<float, Position::UB> view_386 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_g_f32_17 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> view_387 = ub_cv_u.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<float, Position::UB> sh_u_f32_17 = ub_cv_u.get(gu_beat_v_9).as<float>()[4096];
                    const Tensor<uint16_t, Position::UB> view_388 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_17 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_17.ptr(), sh_u_17.ptr(), sh_g_f32_17.ptr(),
                        sh_u_f32_17.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_17.ptr(), ub_h_s1.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<uint8_t, Position::UB> view_389 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint32_t, Position::UB> view_390 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_391 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_391.ptr(), (int32_t)(local_vm0_w0_2));
                }
                ev_h_ready.set();
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_10 = gu_beat_v_9 + 1;
                ev_h_ready.wait();
                if (cmp_127) {
                    const Tensor<uint8_t, Position::UB> slot_224 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_225 = ub_h_sp.get(h_slot_v_17);
                    const int32_t add_193 = h_base0_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_392 = sh_h_ws[((add_193 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_393 = ub_h_q.get(h_slot_v_17);
                    ub_to_gm_pad(view_392, view_393, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_394 = sh_scale_ws[((add_193 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_395 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_396 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_397 = ub_h_sp.get(h_slot_v_17);
                    ub_to_gm_pad(view_394, view_397, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                }
                ev_h_valid.set();
                const int32_t h_s_7 = h_slot_v_17 + 1;
                gu_b_11_state = gu_b_10;
                h_s_8_state = h_s_7;
            }
            const int32_t gu_b_11 = (int32_t)(gu_b_11_state);
            const int32_t h_s_8 = (int32_t)(h_s_8_state);
            const int32_t p0_done_12 = p0_done_11 + 1;
            gu_beat_v_10_state = gu_b_11;
            h_slot_v_18_state = h_s_8;
            p0_done_13_state = p0_done_12;
        } else {
            gu_beat_v_10_state = gu_beat_v_9;
            h_slot_v_18_state = h_slot_v_17;
            p0_done_13_state = p0_done_11;
        }
        const int32_t gu_beat_v_10 = (int32_t)(gu_beat_v_10_state);
        const int32_t h_slot_v_18 = (int32_t)(h_slot_v_18_state);
        const int32_t p0_done_13 = (int32_t)(p0_done_13_state);
        gu_beat_v_11_state = gu_beat_v_10;
        h_slot_v_19_state = h_slot_v_18;
        p0_done_14_state = p0_done_13;
    } else {
        gu_beat_v_11_state = gu_beat_v_9;
        h_slot_v_19_state = h_slot_v_17;
        p0_done_14_state = p0_done_11;
    }
    const int32_t gu_beat_v_11 = (int32_t)(gu_beat_v_11_state);
    const int32_t h_slot_v_19 = (int32_t)(h_slot_v_19_state);
    const int32_t p0_done_14 = (int32_t)(p0_done_14_state);
    if (vid == 0) {
        const Tensor<int32_t, Position::UB> meta_ub = ub_idx;
        ev_r_v2m2.set();
        ev_r_v2m2.wait();
        ascrip::vf_mx_zero_i32_1(ub_idx.ptr());
        ev_r_v2s.set();
        ev_r_v2s.wait();
        ev_r_s2m3.set();
        ev_r_s2m3.wait();
        const GMTensor<int32_t> view_398 = head0_done_ws;
        ub_to_gm_pad(view_398, meta_ub, 1, 64, 0, 0);
        ev_r_off_m32s.set();
        ev_r_off_m32s.wait();
        int32_t global_pos_4_state = 0;
        int32_t total_tiles_s_4_state = 0;
        for (int32_t h = 0; h < H; h += 1) {
            const int32_t global_pos_carry = (int32_t)(global_pos_4_state);
            const int32_t total_tiles_s_carry = (int32_t)(total_tiles_s_4_state);
            const Tensor<int32_t, Position::UB> view_399 = ub_work.slot[0].as<int32_t>();
            const GMTensor<int32_t> view_400 = expert_counts[(h * Eh_pad)];
            gm_to_ub_pad(view_399, view_400, 1, Eh_pad * 4, 0, 0);
            ev_idx_ready.set();
            ev_idx_ready.wait();
            int32_t global_pos_3_state = global_pos_carry;
            int32_t total_tiles_s_3_state = total_tiles_s_carry;
            for (int32_t e_l = 0; e_l < E_per_h; e_l += 1) {
                const int32_t global_pos_carry_1 = (int32_t)(global_pos_3_state);
                const int32_t total_tiles_s_carry_1 = (int32_t)(total_tiles_s_3_state);
                const Tensor<int32_t, Position::UB> point = ub_work.slot[0].as<int32_t>()[e_l];
                const int32_t cnt_e = point.load(0);
                const Tensor<int32_t, Position::UB> point_1 = ub_work.slot[0].as<int32_t>()[(256 + e_l)];
                point_1.store(0, (int32_t)(global_pos_carry_1));
                const Tensor<int32_t, Position::UB> point_2 = ub_work.slot[1].as<int32_t>()[e_l];
                point_2.store(0, (int32_t)(total_tiles_s_carry_1));
                const bool cmp_130 = cnt_e > 0;
                int32_t global_pos_2_state = 0;
                int32_t total_tiles_s_2_state = 0;
                if (cmp_130) {
                    const int32_t idiv_209 = cnt_e / 16;
                    const int32_t idiv_210 = cnt_e % 16;
                    const bool idiv_211 = idiv_210 != 0;
                    const bool idiv_212 = cnt_e < 0;
                    const bool idiv_214 = idiv_212 == false;
                    const bool idiv_215 = idiv_211 && idiv_214;
                    const int32_t idiv_216 = (idiv_215) ? (1) : (0);
                    const int32_t idiv_217 = idiv_209 + idiv_216;
                    const int32_t align = idiv_217 * 16;
                    const int32_t global_pos_1 = global_pos_carry_1 + align;
                    const int32_t idiv_218 = cnt_e / 256;
                    const int32_t idiv_219 = cnt_e % 256;
                    const bool idiv_220 = idiv_219 != 0;
                    const bool idiv_224 = idiv_220 && idiv_214;
                    const int32_t idiv_225 = (idiv_224) ? (1) : (0);
                    const int32_t ceil_div = idiv_218 + idiv_225;
                    const int32_t total_tiles_s_1 = total_tiles_s_carry_1 + ceil_div;
                    global_pos_2_state = global_pos_1;
                    total_tiles_s_2_state = total_tiles_s_1;
                } else {
                    global_pos_2_state = global_pos_carry_1;
                    total_tiles_s_2_state = total_tiles_s_carry_1;
                }
                const int32_t global_pos_2 = (int32_t)(global_pos_2_state);
                const int32_t total_tiles_s_2 = (int32_t)(total_tiles_s_2_state);
                global_pos_3_state = global_pos_2;
                total_tiles_s_3_state = total_tiles_s_2;
            }
            const int32_t global_pos_3 = (int32_t)(global_pos_3_state);
            const int32_t total_tiles_s_3 = (int32_t)(total_tiles_s_3_state);
            const int32_t sub_181 = Eh_pad - E_per_h;
            for (int32_t e_p = 0; e_p < sub_181; e_p += 1) {
                const int32_t add_197 = E_per_h + e_p;
                const Tensor<int32_t, Position::UB> point_3 = ub_work.slot[0].as<int32_t>()[(256 + add_197)];
                point_3.store(0, (int32_t)(0));
                const Tensor<int32_t, Position::UB> point_4 = ub_work.slot[1].as<int32_t>()[add_197];
                point_4.store(0, (int32_t)(0));
            }
            ev_r_s2m3.set();
            ev_r_s2m3.wait();
            const GMTensor<int32_t> view_401 = expert_offsets[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_402 = ub_work.slot[0].as<int32_t>()[256];
            const int32_t mul_280 = Eh_pad * 4;
            ub_to_gm_pad(view_401, view_402, 1, mul_280, 0, 0);
            const GMTensor<int32_t> view_403 = tile_base_ws[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_404 = ub_work.slot[1].as<int32_t>();
            ub_to_gm_pad(view_403, view_404, 1, mul_280, 0, 0);
            ev_r_off_m32s.set();
            ev_r_off_m32s.wait();
            ev_idx_s2m2.set();
            ev_idx_s2m2.wait();
            if (h < 13) {
                ub_idx.store(3 + h, (int32_t)(total_tiles_s_3 - total_tiles_s_carry));
            }
            global_pos_4_state = global_pos_3;
            total_tiles_s_4_state = total_tiles_s_3;
        }
        const int32_t global_pos_4 = (int32_t)(global_pos_4_state);
        const int32_t total_tiles_s_4 = (int32_t)(total_tiles_s_4_state);
        ub_idx.store(0, (int32_t)(total_tiles_s_4));
        ub_idx.store(1, (int32_t)(global_pos_4));
        ub_idx.store(2, (int32_t)(0));
        ev_r_s2m3.set();
        ev_r_s2m3.wait();
        const GMTensor<int32_t> view_405 = meta_out;
        ub_to_gm_pad(view_405, meta_ub, 1, 64, 0, 0);
        ev_r_m32v.set();
        ev_r_m32v.wait();
    }
    ALLVEC_READY<PIPE_MTE3>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    ev_idx_s2m2.set();
    ev_idx_s2m2.wait();
    const bool cmp_132 = my_sh_tiles > 0;
    int32_t h_slot_v_29_state = 0;
    int32_t scat_step_27_state = 0;
    int32_t xf_done_28_state = 0;
    if (cmp_132) {
        int32_t gu_beat_v_19_state = gu_beat_v_11;
        int32_t h_slot_v_26_state = h_slot_v_19;
        int32_t scat_step_26_state = 0;
        int32_t xf_done_27_state = xf_done_8;
        for (int32_t w_sh_1 = 0; w_sh_1 < n_sh_waves; w_sh_1 += 1) {
            const int32_t gu_beat_v_carry_3 = (int32_t)(gu_beat_v_19_state);
            const int32_t h_slot_v_carry_5 = (int32_t)(h_slot_v_26_state);
            const int32_t scat_step_carry_1 = (int32_t)(scat_step_26_state);
            const int32_t xf_done_carry_1 = (int32_t)(xf_done_27_state);
            const bool cmp_133 = odd_sh != 0;
            int32_t has_m1_15_state = 0;
            int32_t m0_idx_12_state = 0;
            int32_t m1_idx_9_state = 0;
            if (cmp_133) {
                const bool cmp_134 = w_sh_1 == 0;
                int32_t has_m1_13_state = 0;
                int32_t m0_idx_10_state = 0;
                int32_t m1_idx_7_state = 0;
                if (cmp_134) {
                    const int32_t m0_idx_8 = my_sh_tiles - 1;
                    has_m1_13_state = 0;
                    m0_idx_10_state = m0_idx_8;
                    m1_idx_7_state = my_sh_tiles;
                } else {
                    const int32_t m0_idx_9 = (w_sh_1 - 1) * 2;
                    const int32_t m1_idx_6 = m0_idx_9 + 1;
                    has_m1_13_state = 1;
                    m0_idx_10_state = m0_idx_9;
                    m1_idx_7_state = m1_idx_6;
                }
                const int32_t has_m1_13 = (int32_t)(has_m1_13_state);
                const int32_t m0_idx_10 = (int32_t)(m0_idx_10_state);
                const int32_t m1_idx_7 = (int32_t)(m1_idx_7_state);
                has_m1_15_state = has_m1_13;
                m0_idx_12_state = m0_idx_10;
                m1_idx_9_state = m1_idx_7;
            } else {
                const int32_t m0_idx_11 = w_sh_1 * 2;
                const int32_t m1_idx_8 = m0_idx_11 + 1;
                has_m1_15_state = 1;
                m0_idx_12_state = m0_idx_11;
                m1_idx_9_state = m1_idx_8;
            }
            const int32_t has_m1_15 = (int32_t)(has_m1_15_state);
            const int32_t m0_idx_12 = (int32_t)(m0_idx_12_state);
            const int32_t m1_idx_9 = (int32_t)(m1_idx_9_state);
            const int32_t sub_187 = (G - 1) - gid;
            const int32_t sh_tid_8 = sub_187 + (m0_idx_12 * G);
            const bool cmp_135 = sh_tid_8 < t0_sh;
            int32_t mod_id_44_state = 0;
            int32_t vm_44_state = 0;
            if (cmp_135) {
                const int32_t row_start_40 = sh_tid_8 * 128;
                const int32_t vm_40 = Min(128, M0 - row_start_40);
                mod_id_44_state = 0;
                vm_44_state = vm_40;
            } else {
                const bool cmp_136 = sh_tid_8 < (t0_sh + t1_sh);
                int32_t mod_id_43_state = 0;
                int32_t vm_43_state = 0;
                if (cmp_136) {
                    const int32_t local_t_16 = sh_tid_8 - t0_sh;
                    const int32_t row_start_41 = M0 + (local_t_16 * 128);
                    const int32_t vm_41 = Min(128, (M0 + M1) - row_start_41);
                    mod_id_43_state = 1;
                    vm_43_state = vm_41;
                } else {
                    const int32_t local_t_17 = (sh_tid_8 - t0_sh) - t1_sh;
                    const int32_t add_204 = M0 + M1;
                    const int32_t row_start_42 = add_204 + (local_t_17 * 128);
                    const int32_t vm_42 = Min(128, (add_204 + M2) - row_start_42);
                    mod_id_43_state = 2;
                    vm_43_state = vm_42;
                }
                const int32_t mod_id_43 = (int32_t)(mod_id_43_state);
                const int32_t vm_43 = (int32_t)(vm_43_state);
                mod_id_44_state = mod_id_43;
                vm_44_state = vm_43;
            }
            const int32_t mod_id_44 = (int32_t)(mod_id_44_state);
            const int32_t vm_44 = (int32_t)(vm_44_state);
            const bool cmp_137 = has_m1_15 != 0;
            int32_t can_pair_11_state = 0;
            int32_t vm_sh1_3_state = 0;
            if (cmp_137) {
                const int32_t sh_tid_9 = sub_187 + (m1_idx_9 * G);
                const bool cmp_138 = sh_tid_9 < t0_sh;
                int32_t mod_id_49_state = 0;
                int32_t vm_49_state = 0;
                if (cmp_138) {
                    const int32_t row_start_45 = sh_tid_9 * 128;
                    const int32_t vm_45 = Min(128, M0 - row_start_45);
                    mod_id_49_state = 0;
                    vm_49_state = vm_45;
                } else {
                    const bool cmp_139 = sh_tid_9 < (t0_sh + t1_sh);
                    int32_t mod_id_48_state = 0;
                    int32_t vm_48_state = 0;
                    if (cmp_139) {
                        const int32_t local_t_18 = sh_tid_9 - t0_sh;
                        const int32_t row_start_46 = M0 + (local_t_18 * 128);
                        const int32_t vm_46 = Min(128, (M0 + M1) - row_start_46);
                        mod_id_48_state = 1;
                        vm_48_state = vm_46;
                    } else {
                        const int32_t local_t_19 = (sh_tid_9 - t0_sh) - t1_sh;
                        const int32_t add_209 = M0 + M1;
                        const int32_t row_start_47 = add_209 + (local_t_19 * 128);
                        const int32_t vm_47 = Min(128, (add_209 + M2) - row_start_47);
                        mod_id_48_state = 2;
                        vm_48_state = vm_47;
                    }
                    const int32_t mod_id_48 = (int32_t)(mod_id_48_state);
                    const int32_t vm_48 = (int32_t)(vm_48_state);
                    mod_id_49_state = mod_id_48;
                    vm_49_state = vm_48;
                }
                const int32_t mod_id_49 = (int32_t)(mod_id_49_state);
                const int32_t vm_49 = (int32_t)(vm_49_state);
                const bool cmp_140 = has_mod == 0;
                int32_t can_pair_10_state = 0;
                if (cmp_140) {
                    can_pair_10_state = 1;
                } else {
                    const bool cmp_141 = mod_id_44 == mod_id_49;
                    int32_t can_pair_9_state = 0;
                    if (cmp_141) {
                        can_pair_9_state = 1;
                    } else {
                        can_pair_9_state = 0;
                    }
                    can_pair_10_state = (int32_t)(can_pair_9_state);
                }
                can_pair_11_state = (int32_t)(can_pair_10_state);
                vm_sh1_3_state = vm_49;
            } else {
                can_pair_11_state = 0;
                vm_sh1_3_state = 0;
            }
            const int32_t can_pair_11 = (int32_t)(can_pair_11_state);
            const int32_t vm_sh1_3 = (int32_t)(vm_sh1_3_state);
            const int32_t add_212 = w_sh_1 + 1;
            const bool cmp_142 = add_212 < n_sh_waves;
            int32_t has_next_w_2_state = 0;
            int32_t local_a_2_state = 0;
            int32_t local_b_3_state = 0;
            int32_t nb_a_2_state = 0;
            int32_t nb_tot_2_state = 0;
            int32_t r_lo_a_2_state = 0;
            int32_t r_lo_b_3_state = 0;
            if (cmp_142) {
                int32_t has_m1_20_state = 0;
                int32_t m0_idx_17_state = 0;
                int32_t m1_idx_13_state = 0;
                if (cmp_133) {
                    const bool cmp_144 = add_212 == 0;
                    int32_t has_m1_18_state = 0;
                    int32_t m0_idx_15_state = 0;
                    int32_t m1_idx_11_state = 0;
                    if (cmp_144) {
                        const int32_t m0_idx_13 = my_sh_tiles - 1;
                        has_m1_18_state = 0;
                        m0_idx_15_state = m0_idx_13;
                        m1_idx_11_state = my_sh_tiles;
                    } else {
                        const int32_t m0_idx_14 = w_sh_1 * 2;
                        const int32_t m1_idx_10 = m0_idx_14 + 1;
                        has_m1_18_state = 1;
                        m0_idx_15_state = m0_idx_14;
                        m1_idx_11_state = m1_idx_10;
                    }
                    const int32_t has_m1_18 = (int32_t)(has_m1_18_state);
                    const int32_t m0_idx_15 = (int32_t)(m0_idx_15_state);
                    const int32_t m1_idx_11 = (int32_t)(m1_idx_11_state);
                    has_m1_20_state = has_m1_18;
                    m0_idx_17_state = m0_idx_15;
                    m1_idx_13_state = m1_idx_11;
                } else {
                    const int32_t m0_idx_16 = add_212 * 2;
                    const int32_t m1_idx_12 = m0_idx_16 + 1;
                    has_m1_20_state = 1;
                    m0_idx_17_state = m0_idx_16;
                    m1_idx_13_state = m1_idx_12;
                }
                const int32_t has_m1_20 = (int32_t)(has_m1_20_state);
                const int32_t m0_idx_17 = (int32_t)(m0_idx_17_state);
                const int32_t m1_idx_13 = (int32_t)(m1_idx_13_state);
                const int32_t sh_tid_10 = sub_187 + (m0_idx_17 * G);
                const bool cmp_145 = sh_tid_10 < t0_sh;
                int32_t row_start_54_state = 0;
                int32_t vm_54_state = 0;
                if (cmp_145) {
                    const int32_t row_start_50 = sh_tid_10 * 128;
                    const int32_t vm_50 = Min(128, M0 - row_start_50);
                    row_start_54_state = row_start_50;
                    vm_54_state = vm_50;
                } else {
                    const bool cmp_146 = sh_tid_10 < (t0_sh + t1_sh);
                    int32_t row_start_53_state = 0;
                    int32_t vm_53_state = 0;
                    if (cmp_146) {
                        const int32_t local_t_20 = sh_tid_10 - t0_sh;
                        const int32_t row_start_51 = M0 + (local_t_20 * 128);
                        const int32_t vm_51 = Min(128, (M0 + M1) - row_start_51);
                        row_start_53_state = row_start_51;
                        vm_53_state = vm_51;
                    } else {
                        const int32_t local_t_21 = (sh_tid_10 - t0_sh) - t1_sh;
                        const int32_t add_216 = M0 + M1;
                        const int32_t row_start_52 = add_216 + (local_t_21 * 128);
                        const int32_t vm_52 = Min(128, (add_216 + M2) - row_start_52);
                        row_start_53_state = row_start_52;
                        vm_53_state = vm_52;
                    }
                    const int32_t row_start_53 = (int32_t)(row_start_53_state);
                    const int32_t vm_53 = (int32_t)(vm_53_state);
                    row_start_54_state = row_start_53;
                    vm_54_state = vm_53;
                }
                const int32_t row_start_54 = (int32_t)(row_start_54_state);
                const int32_t vm_54 = (int32_t)(vm_54_state);
                const int32_t r_lo_a_1 = row_start_54 + sb_sh_row;
                const int32_t local_a_1 = Min(64, Max(vm_54 - sb_sh_row, 0));
                const int32_t idiv_226 = local_a_1 / 2;
                const int32_t idiv_227 = local_a_1 % 2;
                const bool idiv_228 = idiv_227 != 0;
                const bool idiv_229 = local_a_1 < 0;
                const bool idiv_231 = idiv_229 == false;
                const bool idiv_232 = idiv_228 && idiv_231;
                const int32_t idiv_233 = (idiv_232) ? (1) : (0);
                const int32_t nb_a_1 = idiv_226 + idiv_233;
                const bool cmp_147 = has_m1_20 != 0;
                int32_t local_b_2_state = 0;
                int32_t nb_b_2_state = 0;
                int32_t r_lo_b_2_state = 0;
                if (cmp_147) {
                    const int32_t sh_tid_11 = sub_187 + (m1_idx_13 * G);
                    const bool cmp_148 = sh_tid_11 < t0_sh;
                    int32_t row_start_59_state = 0;
                    int32_t vm_59_state = 0;
                    if (cmp_148) {
                        const int32_t row_start_55 = sh_tid_11 * 128;
                        const int32_t vm_55 = Min(128, M0 - row_start_55);
                        row_start_59_state = row_start_55;
                        vm_59_state = vm_55;
                    } else {
                        const bool cmp_149 = sh_tid_11 < (t0_sh + t1_sh);
                        int32_t row_start_58_state = 0;
                        int32_t vm_58_state = 0;
                        if (cmp_149) {
                            const int32_t local_t_22 = sh_tid_11 - t0_sh;
                            const int32_t row_start_56 = M0 + (local_t_22 * 128);
                            const int32_t vm_56 = Min(128, (M0 + M1) - row_start_56);
                            row_start_58_state = row_start_56;
                            vm_58_state = vm_56;
                        } else {
                            const int32_t local_t_23 = (sh_tid_11 - t0_sh) - t1_sh;
                            const int32_t add_221 = M0 + M1;
                            const int32_t row_start_57 = add_221 + (local_t_23 * 128);
                            const int32_t vm_57 = Min(128, (add_221 + M2) - row_start_57);
                            row_start_58_state = row_start_57;
                            vm_58_state = vm_57;
                        }
                        const int32_t row_start_58 = (int32_t)(row_start_58_state);
                        const int32_t vm_58 = (int32_t)(vm_58_state);
                        row_start_59_state = row_start_58;
                        vm_59_state = vm_58;
                    }
                    const int32_t row_start_59 = (int32_t)(row_start_59_state);
                    const int32_t vm_59 = (int32_t)(vm_59_state);
                    const int32_t r_lo_b_1 = row_start_59 + sb_sh_row;
                    const int32_t local_b_1 = Min(64, Max(vm_59 - sb_sh_row, 0));
                    const int32_t idiv_234 = local_b_1 / 2;
                    const int32_t idiv_235 = local_b_1 % 2;
                    const bool idiv_236 = idiv_235 != 0;
                    const bool idiv_237 = local_b_1 < 0;
                    const bool idiv_239 = idiv_237 == false;
                    const bool idiv_240 = idiv_236 && idiv_239;
                    const int32_t idiv_241 = (idiv_240) ? (1) : (0);
                    const int32_t nb_b_1 = idiv_234 + idiv_241;
                    local_b_2_state = local_b_1;
                    nb_b_2_state = nb_b_1;
                    r_lo_b_2_state = r_lo_b_1;
                } else {
                    local_b_2_state = 0;
                    nb_b_2_state = 0;
                    r_lo_b_2_state = 0;
                }
                const int32_t local_b_2 = (int32_t)(local_b_2_state);
                const int32_t nb_b_2 = (int32_t)(nb_b_2_state);
                const int32_t r_lo_b_2 = (int32_t)(r_lo_b_2_state);
                const int32_t nb_tot_1 = nb_a_1 + nb_b_2;
                has_next_w_2_state = 1;
                local_a_2_state = local_a_1;
                local_b_3_state = local_b_2;
                nb_a_2_state = nb_a_1;
                nb_tot_2_state = nb_tot_1;
                r_lo_a_2_state = r_lo_a_1;
                r_lo_b_3_state = r_lo_b_2;
            } else {
                has_next_w_2_state = 0;
                local_a_2_state = 0;
                local_b_3_state = 0;
                nb_a_2_state = 0;
                nb_tot_2_state = 0;
                r_lo_a_2_state = 0;
                r_lo_b_3_state = 0;
            }
            const int32_t has_next_w_2 = (int32_t)(has_next_w_2_state);
            const int32_t local_a_2 = (int32_t)(local_a_2_state);
            const int32_t local_b_3 = (int32_t)(local_b_3_state);
            const int32_t nb_a_2 = (int32_t)(nb_a_2_state);
            const int32_t nb_tot_2 = (int32_t)(nb_tot_2_state);
            const int32_t r_lo_a_2 = (int32_t)(r_lo_a_2_state);
            const int32_t r_lo_b_3 = (int32_t)(r_lo_b_3_state);
            const bool cmp_150 = w_sh_1 == 0;
            int32_t q_done_3_state = 0;
            int32_t wave_next_sent_1_state = 0;
            if (cmp_150) {
                q_done_3_state = q_w1_done_5;
                wave_next_sent_1_state = w1_sent_7;
            } else {
                q_done_3_state = 0;
                wave_next_sent_1_state = 0;
            }
            const int32_t q_done_3 = (int32_t)(q_done_3_state);
            const int32_t wave_next_sent_1 = (int32_t)(wave_next_sent_1_state);
            const bool cmp_151 = can_pair_11 != 0;
            int32_t gu_beat_v_18_state = 0;
            int32_t h_slot_v_25_state = 0;
            int32_t q_done_13_state = 0;
            int32_t scat_step_25_state = 0;
            int32_t wave_next_sent_17_state = 0;
            int32_t xf_done_21_state = 0;
            if (cmp_151) {
                const int32_t local_vm0 = Min(64, Max(vm_44 - sb_sh_row, 0));
                const int32_t local_vm1 = Min(64, Max(vm_sh1_3 - sb_sh_row, 0));
                const int32_t mul_104 = gid * M_max;
                const int32_t h_base0 = (mul_104 + m0_idx_12) * n_sh_h_chunks;
                const int32_t h_base1 = (mul_104 + m1_idx_9) * n_sh_h_chunks;
                int32_t p_start_1_state = 0;
                if (cmp_150) {
                    p_start_1_state = p0_done_14;
                } else {
                    p_start_1_state = 0;
                }
                const int32_t p_start_1 = (int32_t)(p_start_1_state);
                int32_t gu_beat_v_14_state = gu_beat_v_carry_3;
                int32_t h_slot_v_21_state = h_slot_v_carry_5;
                int32_t q_done_8_state = q_done_3;
                int32_t scat_step_16_state = scat_step_carry_1;
                int32_t wave_next_sent_10_state = wave_next_sent_1;
                int32_t xf_done_15_state = xf_done_carry_1;
                for (int32_t p_sh_1 = p_start_1; p_sh_1 < n_sh_h_chunks; p_sh_1 += 1) {
                    const int32_t gu_beat_v_carry_4 = (int32_t)(gu_beat_v_14_state);
                    const int32_t h_slot_v_carry_6 = (int32_t)(h_slot_v_21_state);
                    const int32_t q_done_carry = (int32_t)(q_done_8_state);
                    const int32_t scat_step_carry_2 = (int32_t)(scat_step_16_state);
                    const int32_t wave_next_sent_carry = (int32_t)(wave_next_sent_10_state);
                    const int32_t xf_done_carry_2 = (int32_t)(xf_done_15_state);
                    WAIT_CUBE<PIPE_S>(1);
                    ev_h_valid.wait();
                    if (local_vm0 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_226 = ub_cv_g.get(gu_beat_v_carry_4);
                        const Tensor<uint8_t, Position::UB> slot_227 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<bfloat16_t, Position::UB> sh_g_18 = ub_cv_g.get(gu_beat_v_carry_4);
                        const Tensor<bfloat16_t, Position::UB> sh_u_18 = ub_cv_g.get(gu_beat_v_carry_4)[8192];
                        const Tensor<float, Position::UB> view_406 = ub_cv_g.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> sh_g_f32_18 = ub_cv_g.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> view_407 = ub_cv_g.get(gu_beat_v_carry_4).as<float>()[4096];
                        const Tensor<float, Position::UB> sh_u_f32_18 =
                            ub_cv_g.get(gu_beat_v_carry_4).as<float>()[4096];
                        const Tensor<uint16_t, Position::UB> view_408 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_18 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_18.ptr(), sh_u_18.ptr(), sh_g_f32_18.ptr(),
                            sh_u_f32_18.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_18.ptr(), ub_h_s0.ptr(),
                            (int32_t)(local_vm0));
                    }
                    ev_h_valid.wait();
                    if (local_vm1 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_228 = ub_cv_u.get(gu_beat_v_carry_4);
                        const Tensor<uint8_t, Position::UB> slot_229 = ub_h_q.get((h_slot_v_carry_6 + 1));
                        const Tensor<bfloat16_t, Position::UB> sh_g_19 = ub_cv_u.get(gu_beat_v_carry_4);
                        const Tensor<bfloat16_t, Position::UB> sh_u_19 = ub_cv_u.get(gu_beat_v_carry_4)[8192];
                        const Tensor<float, Position::UB> view_409 = ub_cv_u.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> sh_g_f32_19 = ub_cv_u.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> view_410 = ub_cv_u.get(gu_beat_v_carry_4).as<float>()[4096];
                        const Tensor<float, Position::UB> sh_u_f32_19 =
                            ub_cv_u.get(gu_beat_v_carry_4).as<float>()[4096];
                        const Tensor<uint16_t, Position::UB> view_411 =
                            ub_h_q.get((h_slot_v_carry_6 + 1)).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_19 =
                            ub_h_q.get((h_slot_v_carry_6 + 1)).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_19.ptr(), sh_u_19.ptr(), sh_g_f32_19.ptr(),
                            sh_u_f32_19.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_19.ptr(), ub_h_s2.ptr(),
                            (int32_t)(local_vm1));
                    }
                    VEC_READY<PIPE_V>(1);
                    const int32_t gu_beat_v_12 = gu_beat_v_carry_4 + 1;
                    const bool cmp_155 = q_done_carry < nb_tot_2;
                    int32_t q_done_5_state = 0;
                    int32_t scat_step_9_state = 0;
                    int32_t xf_done_11_state = 0;
                    if (cmp_155) {
                        const int32_t n_step_1 = Min(8, nb_tot_2 - q_done_carry);
                        for (int32_t bi_step_1 = 0; bi_step_1 < n_step_1; bi_step_1 += 1) {
                            const int32_t bi_1 = q_done_carry + bi_step_1;
                            const bool cmp_156 = bi_1 < nb_a_2;
                            int32_t r_cur_7_state = 0;
                            int32_t rn_9_state = 0;
                            if (cmp_156) {
                                const int32_t r_off_2 = bi_1 * 2;
                                const int32_t r_cur_5 = r_lo_a_2 + r_off_2;
                                const int32_t rn_7 = Min(2, local_a_2 - r_off_2);
                                r_cur_7_state = r_cur_5;
                                rn_9_state = rn_7;
                            } else {
                                const int32_t r_off_3 = (bi_1 - nb_a_2) * 2;
                                const int32_t r_cur_6 = r_lo_b_3 + r_off_3;
                                const int32_t rn_8 = Min(2, local_b_3 - r_off_3);
                                r_cur_7_state = r_cur_6;
                                rn_9_state = rn_8;
                            }
                            const int32_t r_cur_7 = (int32_t)(r_cur_7_state);
                            const int32_t rn_9 = (int32_t)(rn_9_state);
                            ev_s0_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_230 = ub_work.slot[1];
                            const Tensor<bfloat16_t, Position::UB> view_412 = ub_work.slot[1];
                            const GMTensor<bfloat16_t> view_413 = x_shared[(r_cur_7 * 6144)];
                            const int32_t mul_106 = rn_9 * 6144;
                            gm_to_ub_pad(view_412, view_413, 1, mul_106 * 2, 0, 0, false, 0, 4);
                            ev_s0_ready.set();
                            ev_s0_ready.wait();
                            ev_hs_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_231 = ub_work.slot[1];
                            ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                slot_231.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_9 * 24));
                            ev_s0_valid.set();
                            ev_hs_ready.set();
                            ev_hs_ready.wait();
                            const GMTensor<uint8_t> view_414 = x_shared_e4m3[(r_cur_7 * 6144)];
                            ub_to_gm_pad(view_414, shq_out_u8, 1, mul_106, 0, 0);
                            const GMTensor<uint8_t> view_415 = x_shared_scale[(r_cur_7 * 192)];
                            ub_to_gm_pad(view_415, shq_sc_2x192, 1, rn_9 * 192, 0, 0);
                            ev_hs_valid.set();
                        }
                        q_done_5_state = q_done_carry + n_step_1;
                        scat_step_9_state = scat_step_carry_2;
                        xf_done_11_state = xf_done_carry_2;
                    } else {
                        const bool cmp_157 = xf_done_carry_2 < n_xf_b;
                        int32_t scat_step_8_state = 0;
                        int32_t xf_done_10_state = 0;
                        if (cmp_157) {
                            const int32_t n_xstep_1 = Min(16, n_xf_b - xf_done_carry_2);
                            for (int32_t xi_step_1 = 0; xi_step_1 < n_xstep_1; xi_step_1 += 1) {
                                const int32_t xi_1 = xf_done_carry_2 + xi_step_1;
                                const int32_t r0_2 = xf_r_lo + (xi_1 * 24);
                                const int32_t rn_10 = Min(24, xf_r_hi - r0_2);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_232 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_416 = x_flat[(r0_2 * 512)];
                                gm_to_ub_pad(slot_232, view_416, 1, (rn_10 * 512) * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_233 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mx4_288(slot_233.ptr(), xf_mx4_ub.ptr(), (int32_t)(rn_10));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_417 = x_flat_mx4[(r0_2 * 288)];
                                ub_to_gm_pad(view_417, xf_mx4_ub, 1, rn_10 * 288, 0, 0);
                                ev_hs_valid.set();
                            }
                            const int32_t xf_done_9 = xf_done_carry_2 + n_xstep_1;
                            scat_step_8_state = scat_step_carry_2;
                            xf_done_10_state = xf_done_9;
                        } else {
                            const bool cmp_158 = scat_step_carry_2 == 0;
                            int32_t scat_step_7_state = 0;
                            if (cmp_158) {
                                simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                    expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                    (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                    (int32_t)(T_cap));
                                scat_step_7_state = 1;
                            } else {
                                const bool cmp_159 = scat_step_carry_2 <= (H * 16);
                                int32_t scat_step_6_state = 0;
                                if (cmp_159) {
                                    const int32_t idx_sc = scat_step_carry_2 - 1;
                                    const int32_t idiv_242 = idx_sc / 16;
                                    const int32_t idiv_243 = idx_sc % 16;
                                    const bool idiv_244 = idiv_243 != 0;
                                    const bool idiv_245 = idx_sc < 0;
                                    const bool idiv_247 = idiv_245 != false;
                                    const bool idiv_248 = idiv_244 && idiv_247;
                                    const int32_t idiv_249 = (idiv_248) ? (1) : (0);
                                    const int32_t h_sc = idiv_242 - idiv_249;
                                    const int32_t sl_sc = idx_sc & 15;
                                    const int32_t idiv_250 = n_route_elems / 16;
                                    const int32_t idiv_251 = n_route_elems % 16;
                                    const bool idiv_252 = idiv_251 != 0;
                                    const bool idiv_253 = n_route_elems < 0;
                                    const bool idiv_255 = idiv_253 == false;
                                    const bool idiv_256 = idiv_252 && idiv_255;
                                    const int32_t idiv_257 = (idiv_256) ? (1) : (0);
                                    const int32_t sc_sz = idiv_250 + idiv_257;
                                    const int32_t i_lo_sc = Min(sl_sc * sc_sz, n_route_elems);
                                    const int32_t i_hi_sc = Min(i_lo_sc + sc_sz, n_route_elems);
                                    const bool cmp_160 = sl_sc == 0;
                                    int32_t is_first_sc_2_state = 0;
                                    if (cmp_160) {
                                        is_first_sc_2_state = 1;
                                    } else {
                                        is_first_sc_2_state = 0;
                                    }
                                    const int32_t is_first_sc_2 = (int32_t)(is_first_sc_2_state);
                                    const bool cmp_161 = i_hi_sc >= n_route_elems;
                                    int32_t is_last_sc_2_state = 0;
                                    if (cmp_161) {
                                        is_last_sc_2_state = 1;
                                    } else {
                                        is_last_sc_2_state = 0;
                                    }
                                    const int32_t is_last_sc_2 = (int32_t)(is_last_sc_2_state);
                                    if (i_lo_sc < i_hi_sc) {
                                        simt::launch<ascrip::simt_mx_route_scatter_slice>(256, topk_indices.ptr(),
                                            core_base.ptr(), expert_offsets.ptr(), row_to_sorted_pos.ptr(),
                                            sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V),
                                            (int32_t)(h_sc), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                            (int32_t)(S_topk), (int32_t)(S_pad_topk), (int32_t)(r_s_lo),
                                            (int32_t)(i_lo_sc), (int32_t)(i_hi_sc), (int32_t)(is_first_sc_2),
                                            (int32_t)(is_last_sc_2), (int32_t)(VH), (int32_t)(N_cap));
                                    }
                                    scat_step_6_state = scat_step_carry_2 + 1;
                                } else {
                                    scat_step_6_state = scat_step_carry_2;
                                }
                                scat_step_7_state = (int32_t)(scat_step_6_state);
                            }
                            scat_step_8_state = (int32_t)(scat_step_7_state);
                            xf_done_10_state = xf_done_carry_2;
                        }
                        const int32_t scat_step_8 = (int32_t)(scat_step_8_state);
                        const int32_t xf_done_10 = (int32_t)(xf_done_10_state);
                        q_done_5_state = q_done_carry;
                        scat_step_9_state = scat_step_8;
                        xf_done_11_state = xf_done_10;
                    }
                    const int32_t q_done_5 = (int32_t)(q_done_5_state);
                    const int32_t scat_step_9 = (int32_t)(scat_step_9_state);
                    const int32_t xf_done_11 = (int32_t)(xf_done_11_state);
                    const bool cmp_163 = has_next_w_2 != 0;
                    int32_t wave_next_sent_5_state = 0;
                    if (cmp_163) {
                        const bool cmp_164 = wave_next_sent_carry == 0;
                        int32_t wave_next_sent_4_state = 0;
                        if (cmp_164) {
                            const bool cmp_165 = q_done_5 >= nb_tot_2;
                            int32_t wave_next_sent_3_state = 0;
                            if (cmp_165) {
                                VEC_READY<PIPE_MTE3>(8);
                                wave_next_sent_3_state = 1;
                            } else {
                                wave_next_sent_3_state = wave_next_sent_carry;
                            }
                            wave_next_sent_4_state = (int32_t)(wave_next_sent_3_state);
                        } else {
                            wave_next_sent_4_state = wave_next_sent_carry;
                        }
                        wave_next_sent_5_state = (int32_t)(wave_next_sent_4_state);
                    } else {
                        wave_next_sent_5_state = wave_next_sent_carry;
                    }
                    const int32_t wave_next_sent_5 = (int32_t)(wave_next_sent_5_state);
                    WAIT_CUBE<PIPE_S>(1);
                    const bool cmp_166 = local_vm0 > 0;
                    if (cmp_166) {
                        const Tensor<bfloat16_t, Position::UB> slot_234 = ub_cv_g.get(gu_beat_v_12);
                        const Tensor<uint8_t, Position::UB> slot_235 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> slot_236 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<bfloat16_t, Position::UB> sh_g_20 = ub_cv_g.get(gu_beat_v_12);
                        const Tensor<bfloat16_t, Position::UB> sh_u_20 = ub_cv_g.get(gu_beat_v_12)[8192];
                        const Tensor<float, Position::UB> view_418 = ub_cv_g.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> sh_g_f32_20 = ub_cv_g.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> view_419 = ub_cv_g.get(gu_beat_v_12).as<float>()[4096];
                        const Tensor<float, Position::UB> sh_u_f32_20 = ub_cv_g.get(gu_beat_v_12).as<float>()[4096];
                        const Tensor<uint16_t, Position::UB> view_420 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_20 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_20.ptr(), sh_u_20.ptr(), sh_g_f32_20.ptr(),
                            sh_u_f32_20.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_20.ptr(), ub_h_s1.ptr(),
                            (int32_t)(local_vm0));
                        const Tensor<uint8_t, Position::UB> view_421 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint32_t, Position::UB> view_422 = ub_h_sp.get(h_slot_v_carry_6).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_423 = ub_h_sp.get(h_slot_v_carry_6).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(
                            ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_423.ptr(), (int32_t)(local_vm0));
                    }
                    ev_h_ready.set();
                    const bool cmp_167 = local_vm1 > 0;
                    if (cmp_167) {
                        const Tensor<bfloat16_t, Position::UB> slot_237 = ub_cv_u.get(gu_beat_v_12);
                        const int32_t add_233 = h_slot_v_carry_6 + 1;
                        const Tensor<uint8_t, Position::UB> slot_238 = ub_h_q.get(add_233);
                        const Tensor<uint8_t, Position::UB> slot_239 = ub_h_sp.get(add_233);
                        const Tensor<bfloat16_t, Position::UB> sh_g_21 = ub_cv_u.get(gu_beat_v_12);
                        const Tensor<bfloat16_t, Position::UB> sh_u_21 = ub_cv_u.get(gu_beat_v_12)[8192];
                        const Tensor<float, Position::UB> view_424 = ub_cv_u.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> sh_g_f32_21 = ub_cv_u.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> view_425 = ub_cv_u.get(gu_beat_v_12).as<float>()[4096];
                        const Tensor<float, Position::UB> sh_u_f32_21 = ub_cv_u.get(gu_beat_v_12).as<float>()[4096];
                        const Tensor<uint16_t, Position::UB> view_426 = ub_h_q.get(add_233).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_21 = ub_h_q.get(add_233).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_21.ptr(), sh_u_21.ptr(), sh_g_f32_21.ptr(),
                            sh_u_f32_21.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_21.ptr(), ub_h_s3.ptr(),
                            (int32_t)(local_vm1));
                        const Tensor<uint8_t, Position::UB> view_427 = ub_h_sp.get(add_233);
                        const Tensor<uint32_t, Position::UB> view_428 = ub_h_sp.get(add_233).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_429 = ub_h_sp.get(add_233).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(
                            ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_429.ptr(), (int32_t)(local_vm1));
                    }
                    ev_h_ready.set();
                    VEC_READY<PIPE_V>(1);
                    const int32_t gu_beat_v_13 = gu_beat_v_12 + 1;
                    ev_h_ready.wait();
                    if (cmp_166) {
                        const Tensor<uint8_t, Position::UB> slot_240 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> slot_241 = ub_h_sp.get(h_slot_v_carry_6);
                        const int32_t add_235 = h_base0 + p_sh_1;
                        const GMTensor<uint8_t> view_430 = sh_h_ws[((add_235 * 32768) + (sb_sh_row * 256))];
                        const Tensor<uint8_t, Position::UB> view_431 = ub_h_q.get(h_slot_v_carry_6);
                        ub_to_gm_pad(view_430, view_431, 1, local_vm0 * 256, 0, 0, 4);
                        const GMTensor<uint8_t> view_432 = sh_scale_ws[((add_235 * 1024) + (sb_sh_row * 8))];
                        const Tensor<uint8_t, Position::UB> view_433 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> view_434 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> view_435 = ub_h_sp.get(h_slot_v_carry_6);
                        ub_to_gm_pad(view_432, view_435, 1, local_vm0 * 8, 0, 0, 4);
                    }
                    ev_h_valid.set();
                    ev_h_ready.wait();
                    if (cmp_167) {
                        const int32_t add_238 = h_slot_v_carry_6 + 1;
                        const Tensor<uint8_t, Position::UB> slot_242 = ub_h_q.get(add_238);
                        const Tensor<uint8_t, Position::UB> slot_243 = ub_h_sp.get(add_238);
                        const int32_t add_240 = h_base1 + p_sh_1;
                        const GMTensor<uint8_t> view_436 = sh_h_ws[((add_240 * 32768) + (sb_sh_row * 256))];
                        const Tensor<uint8_t, Position::UB> view_437 = ub_h_q.get(add_238);
                        ub_to_gm_pad(view_436, view_437, 1, local_vm1 * 256, 0, 0, 4);
                        const GMTensor<uint8_t> view_438 = sh_scale_ws[((add_240 * 1024) + (sb_sh_row * 8))];
                        const Tensor<uint8_t, Position::UB> view_439 = ub_h_sp.get(add_238);
                        const Tensor<uint8_t, Position::UB> view_440 = ub_h_sp.get(add_238);
                        const Tensor<uint8_t, Position::UB> view_441 = ub_h_sp.get(add_238);
                        ub_to_gm_pad(view_438, view_441, 1, local_vm1 * 8, 0, 0, 4);
                    }
                    ev_h_valid.set();
                    const int32_t h_slot_v_20 = h_slot_v_carry_6 + 2;
                    const bool cmp_170 = q_done_5 < nb_tot_2;
                    int32_t q_done_7_state = 0;
                    int32_t scat_step_15_state = 0;
                    int32_t xf_done_14_state = 0;
                    if (cmp_170) {
                        const int32_t n_step_2 = Min(8, nb_tot_2 - q_done_5);
                        for (int32_t bi_step_2 = 0; bi_step_2 < n_step_2; bi_step_2 += 1) {
                            const int32_t bi_2 = q_done_5 + bi_step_2;
                            const bool cmp_171 = bi_2 < nb_a_2;
                            int32_t r_cur_11_state = 0;
                            int32_t rn_14_state = 0;
                            if (cmp_171) {
                                const int32_t r_off_4 = bi_2 * 2;
                                const int32_t r_cur_9 = r_lo_a_2 + r_off_4;
                                const int32_t rn_12 = Min(2, local_a_2 - r_off_4);
                                r_cur_11_state = r_cur_9;
                                rn_14_state = rn_12;
                            } else {
                                const int32_t r_off_5 = (bi_2 - nb_a_2) * 2;
                                const int32_t r_cur_10 = r_lo_b_3 + r_off_5;
                                const int32_t rn_13 = Min(2, local_b_3 - r_off_5);
                                r_cur_11_state = r_cur_10;
                                rn_14_state = rn_13;
                            }
                            const int32_t r_cur_11 = (int32_t)(r_cur_11_state);
                            const int32_t rn_14 = (int32_t)(rn_14_state);
                            ev_s0_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_244 = ub_work.slot[1];
                            const Tensor<bfloat16_t, Position::UB> view_442 = ub_work.slot[1];
                            const GMTensor<bfloat16_t> view_443 = x_shared[(r_cur_11 * 6144)];
                            const int32_t mul_120 = rn_14 * 6144;
                            gm_to_ub_pad(view_442, view_443, 1, mul_120 * 2, 0, 0, false, 0, 4);
                            ev_s0_ready.set();
                            ev_s0_ready.wait();
                            ev_hs_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_245 = ub_work.slot[1];
                            ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                slot_245.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_14 * 24));
                            ev_s0_valid.set();
                            ev_hs_ready.set();
                            ev_hs_ready.wait();
                            const GMTensor<uint8_t> view_444 = x_shared_e4m3[(r_cur_11 * 6144)];
                            ub_to_gm_pad(view_444, shq_out_u8, 1, mul_120, 0, 0);
                            const GMTensor<uint8_t> view_445 = x_shared_scale[(r_cur_11 * 192)];
                            ub_to_gm_pad(view_445, shq_sc_2x192, 1, rn_14 * 192, 0, 0);
                            ev_hs_valid.set();
                        }
                        q_done_7_state = q_done_5 + n_step_2;
                        scat_step_15_state = scat_step_9;
                        xf_done_14_state = xf_done_11;
                    } else {
                        const bool cmp_172 = xf_done_11 < n_xf_b;
                        int32_t scat_step_14_state = 0;
                        int32_t xf_done_13_state = 0;
                        if (cmp_172) {
                            const int32_t n_xstep_2 = Min(16, n_xf_b - xf_done_11);
                            for (int32_t xi_step_2 = 0; xi_step_2 < n_xstep_2; xi_step_2 += 1) {
                                const int32_t xi_2 = xf_done_11 + xi_step_2;
                                const int32_t r0_3 = xf_r_lo + (xi_2 * 24);
                                const int32_t rn_15 = Min(24, xf_r_hi - r0_3);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_246 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_446 = x_flat[(r0_3 * 512)];
                                gm_to_ub_pad(slot_246, view_446, 1, (rn_15 * 512) * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_247 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mx4_288(slot_247.ptr(), xf_mx4_ub.ptr(), (int32_t)(rn_15));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_447 = x_flat_mx4[(r0_3 * 288)];
                                ub_to_gm_pad(view_447, xf_mx4_ub, 1, rn_15 * 288, 0, 0);
                                ev_hs_valid.set();
                            }
                            const int32_t xf_done_12 = xf_done_11 + n_xstep_2;
                            scat_step_14_state = scat_step_9;
                            xf_done_13_state = xf_done_12;
                        } else {
                            const bool cmp_173 = scat_step_9 == 0;
                            int32_t scat_step_13_state = 0;
                            if (cmp_173) {
                                simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                    expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                    (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                    (int32_t)(T_cap));
                                scat_step_13_state = 1;
                            } else {
                                const bool cmp_174 = scat_step_9 <= (H * 16);
                                int32_t scat_step_12_state = 0;
                                if (cmp_174) {
                                    const int32_t idx_sc_1 = scat_step_9 - 1;
                                    const int32_t idiv_258 = idx_sc_1 / 16;
                                    const int32_t idiv_259 = idx_sc_1 % 16;
                                    const bool idiv_260 = idiv_259 != 0;
                                    const bool idiv_261 = idx_sc_1 < 0;
                                    const bool idiv_263 = idiv_261 != false;
                                    const bool idiv_264 = idiv_260 && idiv_263;
                                    const int32_t idiv_265 = (idiv_264) ? (1) : (0);
                                    const int32_t h_sc_1 = idiv_258 - idiv_265;
                                    const int32_t sl_sc_1 = idx_sc_1 & 15;
                                    const int32_t idiv_266 = n_route_elems / 16;
                                    const int32_t idiv_267 = n_route_elems % 16;
                                    const bool idiv_268 = idiv_267 != 0;
                                    const bool idiv_269 = n_route_elems < 0;
                                    const bool idiv_271 = idiv_269 == false;
                                    const bool idiv_272 = idiv_268 && idiv_271;
                                    const int32_t idiv_273 = (idiv_272) ? (1) : (0);
                                    const int32_t sc_sz_1 = idiv_266 + idiv_273;
                                    const int32_t i_lo_sc_1 = Min(sl_sc_1 * sc_sz_1, n_route_elems);
                                    const int32_t i_hi_sc_1 = Min(i_lo_sc_1 + sc_sz_1, n_route_elems);
                                    const bool cmp_175 = sl_sc_1 == 0;
                                    int32_t is_first_sc_5_state = 0;
                                    if (cmp_175) {
                                        is_first_sc_5_state = 1;
                                    } else {
                                        is_first_sc_5_state = 0;
                                    }
                                    const int32_t is_first_sc_5 = (int32_t)(is_first_sc_5_state);
                                    const bool cmp_176 = i_hi_sc_1 >= n_route_elems;
                                    int32_t is_last_sc_5_state = 0;
                                    if (cmp_176) {
                                        is_last_sc_5_state = 1;
                                    } else {
                                        is_last_sc_5_state = 0;
                                    }
                                    const int32_t is_last_sc_5 = (int32_t)(is_last_sc_5_state);
                                    if (i_lo_sc_1 < i_hi_sc_1) {
                                        simt::launch<ascrip::simt_mx_route_scatter_slice>(256, topk_indices.ptr(),
                                            core_base.ptr(), expert_offsets.ptr(), row_to_sorted_pos.ptr(),
                                            sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V),
                                            (int32_t)(h_sc_1), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                            (int32_t)(S_topk), (int32_t)(S_pad_topk), (int32_t)(r_s_lo),
                                            (int32_t)(i_lo_sc_1), (int32_t)(i_hi_sc_1), (int32_t)(is_first_sc_5),
                                            (int32_t)(is_last_sc_5), (int32_t)(VH), (int32_t)(N_cap));
                                    }
                                    scat_step_12_state = scat_step_9 + 1;
                                } else {
                                    scat_step_12_state = scat_step_9;
                                }
                                scat_step_13_state = (int32_t)(scat_step_12_state);
                            }
                            scat_step_14_state = (int32_t)(scat_step_13_state);
                            xf_done_13_state = xf_done_11;
                        }
                        const int32_t scat_step_14 = (int32_t)(scat_step_14_state);
                        const int32_t xf_done_13 = (int32_t)(xf_done_13_state);
                        q_done_7_state = q_done_5;
                        scat_step_15_state = scat_step_14;
                        xf_done_14_state = xf_done_13;
                    }
                    const int32_t q_done_7 = (int32_t)(q_done_7_state);
                    const int32_t scat_step_15 = (int32_t)(scat_step_15_state);
                    const int32_t xf_done_14 = (int32_t)(xf_done_14_state);
                    const bool cmp_178 = has_next_w_2 != 0;
                    int32_t wave_next_sent_9_state = 0;
                    if (cmp_178) {
                        const bool cmp_179 = wave_next_sent_5 == 0;
                        int32_t wave_next_sent_8_state = 0;
                        if (cmp_179) {
                            const bool cmp_180 = q_done_7 >= nb_tot_2;
                            int32_t wave_next_sent_7_state = 0;
                            if (cmp_180) {
                                VEC_READY<PIPE_MTE3>(8);
                                wave_next_sent_7_state = 1;
                            } else {
                                wave_next_sent_7_state = wave_next_sent_5;
                            }
                            wave_next_sent_8_state = (int32_t)(wave_next_sent_7_state);
                        } else {
                            wave_next_sent_8_state = wave_next_sent_5;
                        }
                        wave_next_sent_9_state = (int32_t)(wave_next_sent_8_state);
                    } else {
                        wave_next_sent_9_state = wave_next_sent_5;
                    }
                    const int32_t wave_next_sent_9 = (int32_t)(wave_next_sent_9_state);
                    gu_beat_v_14_state = gu_beat_v_13;
                    h_slot_v_21_state = h_slot_v_20;
                    q_done_8_state = q_done_7;
                    scat_step_16_state = scat_step_15;
                    wave_next_sent_10_state = wave_next_sent_9;
                    xf_done_15_state = xf_done_14;
                }
                const int32_t gu_beat_v_14 = (int32_t)(gu_beat_v_14_state);
                const int32_t h_slot_v_21 = (int32_t)(h_slot_v_21_state);
                const int32_t q_done_8 = (int32_t)(q_done_8_state);
                const int32_t scat_step_16 = (int32_t)(scat_step_16_state);
                const int32_t wave_next_sent_10 = (int32_t)(wave_next_sent_10_state);
                const int32_t xf_done_15 = (int32_t)(xf_done_15_state);
                gu_beat_v_18_state = gu_beat_v_14;
                h_slot_v_25_state = h_slot_v_21;
                q_done_13_state = q_done_8;
                scat_step_25_state = scat_step_16;
                wave_next_sent_17_state = wave_next_sent_10;
                xf_done_21_state = xf_done_15;
            } else {
                const int32_t m_end_1 = (m0_idx_12 + 1) + has_m1_15;
                int32_t gu_beat_v_17_state = gu_beat_v_carry_3;
                int32_t h_slot_v_24_state = h_slot_v_carry_5;
                int32_t q_done_12_state = q_done_3;
                int32_t scat_step_24_state = scat_step_carry_1;
                int32_t wave_next_sent_16_state = wave_next_sent_1;
                int32_t xf_done_20_state = xf_done_carry_1;
                for (int32_t m_idx_1 = m0_idx_12; m_idx_1 < m_end_1; m_idx_1 += 1) {
                    const int32_t gu_beat_v_carry_5 = (int32_t)(gu_beat_v_17_state);
                    const int32_t h_slot_v_carry_7 = (int32_t)(h_slot_v_24_state);
                    const int32_t q_done_carry_1 = (int32_t)(q_done_12_state);
                    const int32_t scat_step_carry_3 = (int32_t)(scat_step_24_state);
                    const int32_t wave_next_sent_carry_1 = (int32_t)(wave_next_sent_16_state);
                    const int32_t xf_done_carry_3 = (int32_t)(xf_done_20_state);
                    const int32_t sh_tid_12 = ((G - 1) - gid) + (m_idx_1 * G);
                    const bool cmp_181 = sh_tid_12 < t0_sh;
                    int32_t vm_64_state = 0;
                    if (cmp_181) {
                        const int32_t row_start_60 = sh_tid_12 * 128;
                        vm_64_state = Min(128, M0 - row_start_60);
                    } else {
                        const bool cmp_182 = sh_tid_12 < (t0_sh + t1_sh);
                        int32_t vm_63_state = 0;
                        if (cmp_182) {
                            const int32_t local_t_24 = sh_tid_12 - t0_sh;
                            const int32_t row_start_61 = M0 + (local_t_24 * 128);
                            vm_63_state = Min(128, (M0 + M1) - row_start_61);
                        } else {
                            const int32_t local_t_25 = (sh_tid_12 - t0_sh) - t1_sh;
                            const int32_t add_252 = M0 + M1;
                            const int32_t row_start_62 = add_252 + (local_t_25 * 128);
                            vm_63_state = Min(128, (add_252 + M2) - row_start_62);
                        }
                        vm_64_state = (int32_t)(vm_63_state);
                    }
                    const int32_t vm_64 = (int32_t)(vm_64_state);
                    const int32_t local_vm_sh = Min(64, Max(vm_64 - sb_sh_row, 0));
                    const int32_t h_base = ((gid * M_max) + m_idx_1) * n_sh_h_chunks;
                    const bool cmp_183 = w_sh_1 == 0;
                    int32_t p_start_s_2_state = 0;
                    if (cmp_183) {
                        const bool cmp_184 = m_idx_1 == m0_idx_12;
                        int32_t p_start_s_1_state = 0;
                        if (cmp_184) {
                            p_start_s_1_state = p0_done_14;
                        } else {
                            p_start_s_1_state = 0;
                        }
                        p_start_s_2_state = (int32_t)(p_start_s_1_state);
                    } else {
                        p_start_s_2_state = 0;
                    }
                    const int32_t p_start_s_2 = (int32_t)(p_start_s_2_state);
                    int32_t gu_beat_v_16_state = gu_beat_v_carry_5;
                    int32_t h_slot_v_23_state = h_slot_v_carry_7;
                    int32_t q_done_11_state = q_done_carry_1;
                    int32_t scat_step_23_state = scat_step_carry_3;
                    int32_t wave_next_sent_15_state = wave_next_sent_carry_1;
                    int32_t xf_done_19_state = xf_done_carry_3;
                    for (int32_t p_sh_2 = p_start_s_2; p_sh_2 < n_sh_h_chunks; p_sh_2 += 1) {
                        const int32_t gu_beat_v_carry_6 = (int32_t)(gu_beat_v_16_state);
                        const int32_t h_slot_v_carry_8 = (int32_t)(h_slot_v_23_state);
                        const int32_t q_done_carry_2 = (int32_t)(q_done_11_state);
                        const int32_t scat_step_carry_4 = (int32_t)(scat_step_23_state);
                        const int32_t wave_next_sent_carry_2 = (int32_t)(wave_next_sent_15_state);
                        const int32_t xf_done_carry_4 = (int32_t)(xf_done_19_state);
                        WAIT_CUBE<PIPE_S>(1);
                        ev_h_valid.wait();
                        const bool cmp_185 = local_vm_sh > 0;
                        if (cmp_185) {
                            const Tensor<bfloat16_t, Position::UB> slot_248 = ub_cv_g.get(gu_beat_v_carry_6);
                            const Tensor<uint8_t, Position::UB> slot_249 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<bfloat16_t, Position::UB> sh_g_22 = ub_cv_g.get(gu_beat_v_carry_6);
                            const Tensor<bfloat16_t, Position::UB> sh_u_22 = ub_cv_g.get(gu_beat_v_carry_6)[8192];
                            const Tensor<float, Position::UB> view_448 = ub_cv_g.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_22 = ub_cv_g.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> view_449 =
                                ub_cv_g.get(gu_beat_v_carry_6).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_22 =
                                ub_cv_g.get(gu_beat_v_carry_6).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_450 = ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_22 =
                                ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_22.ptr(), sh_u_22.ptr(), sh_g_f32_22.ptr(),
                                sh_u_f32_22.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_22.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm_sh));
                            const Tensor<bfloat16_t, Position::UB> slot_250 = ub_cv_u.get(gu_beat_v_carry_6);
                            const Tensor<uint8_t, Position::UB> slot_251 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> slot_252 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<bfloat16_t, Position::UB> sh_g_23 = ub_cv_u.get(gu_beat_v_carry_6);
                            const Tensor<bfloat16_t, Position::UB> sh_u_23 = ub_cv_u.get(gu_beat_v_carry_6)[8192];
                            const Tensor<float, Position::UB> view_451 = ub_cv_u.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> sh_g_f32_23 = ub_cv_u.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> view_452 =
                                ub_cv_u.get(gu_beat_v_carry_6).as<float>()[4096];
                            const Tensor<float, Position::UB> sh_u_f32_23 =
                                ub_cv_u.get(gu_beat_v_carry_6).as<float>()[4096];
                            const Tensor<uint16_t, Position::UB> view_453 = ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_23 =
                                ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_23.ptr(), sh_u_23.ptr(), sh_g_f32_23.ptr(),
                                sh_u_f32_23.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_23.ptr(), ub_h_s1.ptr(),
                                (int32_t)(local_vm_sh));
                            const Tensor<uint8_t, Position::UB> view_454 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint32_t, Position::UB> view_455 =
                                ub_h_sp.get(h_slot_v_carry_8).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_456 =
                                ub_h_sp.get(h_slot_v_carry_8).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_456.ptr(), (int32_t)(local_vm_sh));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_beat_v_15 = gu_beat_v_carry_6 + 1;
                        ev_h_ready.wait();
                        if (cmp_185) {
                            const Tensor<uint8_t, Position::UB> slot_253 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> slot_254 = ub_h_sp.get(h_slot_v_carry_8);
                            const int32_t add_256 = h_base + p_sh_2;
                            const GMTensor<uint8_t> view_457 = sh_h_ws[((add_256 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_458 = ub_h_q.get(h_slot_v_carry_8);
                            ub_to_gm_pad(view_457, view_458, 1, local_vm_sh * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_459 = sh_scale_ws[((add_256 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_460 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> view_461 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> view_462 = ub_h_sp.get(h_slot_v_carry_8);
                            ub_to_gm_pad(view_459, view_462, 1, local_vm_sh * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        const int32_t h_slot_v_22 = h_slot_v_carry_8 + 1;
                        const bool cmp_187 = q_done_carry_2 < nb_tot_2;
                        int32_t q_done_10_state = 0;
                        int32_t scat_step_22_state = 0;
                        int32_t xf_done_18_state = 0;
                        if (cmp_187) {
                            const int32_t n_step_3 = Min(8, nb_tot_2 - q_done_carry_2);
                            for (int32_t bi_step_3 = 0; bi_step_3 < n_step_3; bi_step_3 += 1) {
                                const int32_t bi_3 = q_done_carry_2 + bi_step_3;
                                const bool cmp_188 = bi_3 < nb_a_2;
                                int32_t r_cur_15_state = 0;
                                int32_t rn_19_state = 0;
                                if (cmp_188) {
                                    const int32_t r_off_6 = bi_3 * 2;
                                    const int32_t r_cur_13 = r_lo_a_2 + r_off_6;
                                    const int32_t rn_17 = Min(2, local_a_2 - r_off_6);
                                    r_cur_15_state = r_cur_13;
                                    rn_19_state = rn_17;
                                } else {
                                    const int32_t r_off_7 = (bi_3 - nb_a_2) * 2;
                                    const int32_t r_cur_14 = r_lo_b_3 + r_off_7;
                                    const int32_t rn_18 = Min(2, local_b_3 - r_off_7);
                                    r_cur_15_state = r_cur_14;
                                    rn_19_state = rn_18;
                                }
                                const int32_t r_cur_15 = (int32_t)(r_cur_15_state);
                                const int32_t rn_19 = (int32_t)(rn_19_state);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_255 = ub_work.slot[1];
                                const Tensor<bfloat16_t, Position::UB> view_463 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_464 = x_shared[(r_cur_15 * 6144)];
                                const int32_t mul_136 = rn_19 * 6144;
                                gm_to_ub_pad(view_463, view_464, 1, mul_136 * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_256 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                    slot_256.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_19 * 24));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_465 = x_shared_e4m3[(r_cur_15 * 6144)];
                                ub_to_gm_pad(view_465, shq_out_u8, 1, mul_136, 0, 0);
                                const GMTensor<uint8_t> view_466 = x_shared_scale[(r_cur_15 * 192)];
                                ub_to_gm_pad(view_466, shq_sc_2x192, 1, rn_19 * 192, 0, 0);
                                ev_hs_valid.set();
                            }
                            q_done_10_state = q_done_carry_2 + n_step_3;
                            scat_step_22_state = scat_step_carry_4;
                            xf_done_18_state = xf_done_carry_4;
                        } else {
                            const bool cmp_189 = xf_done_carry_4 < n_xf_b;
                            int32_t scat_step_21_state = 0;
                            int32_t xf_done_17_state = 0;
                            if (cmp_189) {
                                const int32_t n_xstep_3 = Min(16, n_xf_b - xf_done_carry_4);
                                for (int32_t xi_step_3 = 0; xi_step_3 < n_xstep_3; xi_step_3 += 1) {
                                    const int32_t xi_3 = xf_done_carry_4 + xi_step_3;
                                    const int32_t r0_4 = xf_r_lo + (xi_3 * 24);
                                    const int32_t rn_20 = Min(24, xf_r_hi - r0_4);
                                    ev_s0_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_257 = ub_work.slot[1];
                                    const GMTensor<bfloat16_t> view_467 = x_flat[(r0_4 * 512)];
                                    gm_to_ub_pad(slot_257, view_467, 1, (rn_20 * 512) * 2, 0, 0, false, 0, 4);
                                    ev_s0_ready.set();
                                    ev_s0_ready.wait();
                                    ev_hs_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_258 = ub_work.slot[1];
                                    ascrip::vf_mx_quant_bf16_to_mx4_288(
                                        slot_258.ptr(), xf_mx4_ub.ptr(), (int32_t)(rn_20));
                                    ev_s0_valid.set();
                                    ev_hs_ready.set();
                                    ev_hs_ready.wait();
                                    const GMTensor<uint8_t> view_468 = x_flat_mx4[(r0_4 * 288)];
                                    ub_to_gm_pad(view_468, xf_mx4_ub, 1, rn_20 * 288, 0, 0);
                                    ev_hs_valid.set();
                                }
                                const int32_t xf_done_16 = xf_done_carry_4 + n_xstep_3;
                                scat_step_21_state = scat_step_carry_4;
                                xf_done_17_state = xf_done_16;
                            } else {
                                const bool cmp_190 = scat_step_carry_4 == 0;
                                int32_t scat_step_20_state = 0;
                                if (cmp_190) {
                                    simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                        expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                        (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                        (int32_t)(T_cap));
                                    scat_step_20_state = 1;
                                } else {
                                    const bool cmp_191 = scat_step_carry_4 <= (H * 16);
                                    int32_t scat_step_19_state = 0;
                                    if (cmp_191) {
                                        const int32_t idx_sc_2 = scat_step_carry_4 - 1;
                                        const int32_t idiv_274 = idx_sc_2 / 16;
                                        const int32_t idiv_275 = idx_sc_2 % 16;
                                        const bool idiv_276 = idiv_275 != 0;
                                        const bool idiv_277 = idx_sc_2 < 0;
                                        const bool idiv_279 = idiv_277 != false;
                                        const bool idiv_280 = idiv_276 && idiv_279;
                                        const int32_t idiv_281 = (idiv_280) ? (1) : (0);
                                        const int32_t h_sc_2 = idiv_274 - idiv_281;
                                        const int32_t sl_sc_2 = idx_sc_2 & 15;
                                        const int32_t idiv_282 = n_route_elems / 16;
                                        const int32_t idiv_283 = n_route_elems % 16;
                                        const bool idiv_284 = idiv_283 != 0;
                                        const bool idiv_285 = n_route_elems < 0;
                                        const bool idiv_287 = idiv_285 == false;
                                        const bool idiv_288 = idiv_284 && idiv_287;
                                        const int32_t idiv_289 = (idiv_288) ? (1) : (0);
                                        const int32_t sc_sz_2 = idiv_282 + idiv_289;
                                        const int32_t i_lo_sc_2 = Min(sl_sc_2 * sc_sz_2, n_route_elems);
                                        const int32_t i_hi_sc_2 = Min(i_lo_sc_2 + sc_sz_2, n_route_elems);
                                        const bool cmp_192 = sl_sc_2 == 0;
                                        int32_t is_first_sc_8_state = 0;
                                        if (cmp_192) {
                                            is_first_sc_8_state = 1;
                                        } else {
                                            is_first_sc_8_state = 0;
                                        }
                                        const int32_t is_first_sc_8 = (int32_t)(is_first_sc_8_state);
                                        const bool cmp_193 = i_hi_sc_2 >= n_route_elems;
                                        int32_t is_last_sc_8_state = 0;
                                        if (cmp_193) {
                                            is_last_sc_8_state = 1;
                                        } else {
                                            is_last_sc_8_state = 0;
                                        }
                                        const int32_t is_last_sc_8 = (int32_t)(is_last_sc_8_state);
                                        if (i_lo_sc_2 < i_hi_sc_2) {
                                            simt::launch<ascrip::simt_mx_route_scatter_slice>(256, topk_indices.ptr(),
                                                core_base.ptr(), expert_offsets.ptr(), row_to_sorted_pos.ptr(),
                                                sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V),
                                                (int32_t)(h_sc_2), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                                (int32_t)(S_topk), (int32_t)(S_pad_topk), (int32_t)(r_s_lo),
                                                (int32_t)(i_lo_sc_2), (int32_t)(i_hi_sc_2), (int32_t)(is_first_sc_8),
                                                (int32_t)(is_last_sc_8), (int32_t)(VH), (int32_t)(N_cap));
                                        }
                                        scat_step_19_state = scat_step_carry_4 + 1;
                                    } else {
                                        scat_step_19_state = scat_step_carry_4;
                                    }
                                    scat_step_20_state = (int32_t)(scat_step_19_state);
                                }
                                scat_step_21_state = (int32_t)(scat_step_20_state);
                                xf_done_17_state = xf_done_carry_4;
                            }
                            const int32_t scat_step_21 = (int32_t)(scat_step_21_state);
                            const int32_t xf_done_17 = (int32_t)(xf_done_17_state);
                            q_done_10_state = q_done_carry_2;
                            scat_step_22_state = scat_step_21;
                            xf_done_18_state = xf_done_17;
                        }
                        const int32_t q_done_10 = (int32_t)(q_done_10_state);
                        const int32_t scat_step_22 = (int32_t)(scat_step_22_state);
                        const int32_t xf_done_18 = (int32_t)(xf_done_18_state);
                        const bool cmp_195 = has_next_w_2 != 0;
                        int32_t wave_next_sent_14_state = 0;
                        if (cmp_195) {
                            const bool cmp_196 = wave_next_sent_carry_2 == 0;
                            int32_t wave_next_sent_13_state = 0;
                            if (cmp_196) {
                                const bool cmp_197 = q_done_10 >= nb_tot_2;
                                int32_t wave_next_sent_12_state = 0;
                                if (cmp_197) {
                                    VEC_READY<PIPE_MTE3>(8);
                                    wave_next_sent_12_state = 1;
                                } else {
                                    wave_next_sent_12_state = wave_next_sent_carry_2;
                                }
                                wave_next_sent_13_state = (int32_t)(wave_next_sent_12_state);
                            } else {
                                wave_next_sent_13_state = wave_next_sent_carry_2;
                            }
                            wave_next_sent_14_state = (int32_t)(wave_next_sent_13_state);
                        } else {
                            wave_next_sent_14_state = wave_next_sent_carry_2;
                        }
                        const int32_t wave_next_sent_14 = (int32_t)(wave_next_sent_14_state);
                        gu_beat_v_16_state = gu_beat_v_15;
                        h_slot_v_23_state = h_slot_v_22;
                        q_done_11_state = q_done_10;
                        scat_step_23_state = scat_step_22;
                        wave_next_sent_15_state = wave_next_sent_14;
                        xf_done_19_state = xf_done_18;
                    }
                    const int32_t gu_beat_v_16 = (int32_t)(gu_beat_v_16_state);
                    const int32_t h_slot_v_23 = (int32_t)(h_slot_v_23_state);
                    const int32_t q_done_11 = (int32_t)(q_done_11_state);
                    const int32_t scat_step_23 = (int32_t)(scat_step_23_state);
                    const int32_t wave_next_sent_15 = (int32_t)(wave_next_sent_15_state);
                    const int32_t xf_done_19 = (int32_t)(xf_done_19_state);
                    gu_beat_v_17_state = gu_beat_v_16;
                    h_slot_v_24_state = h_slot_v_23;
                    q_done_12_state = q_done_11;
                    scat_step_24_state = scat_step_23;
                    wave_next_sent_16_state = wave_next_sent_15;
                    xf_done_20_state = xf_done_19;
                }
                const int32_t gu_beat_v_17 = (int32_t)(gu_beat_v_17_state);
                const int32_t h_slot_v_24 = (int32_t)(h_slot_v_24_state);
                const int32_t q_done_12 = (int32_t)(q_done_12_state);
                const int32_t scat_step_24 = (int32_t)(scat_step_24_state);
                const int32_t wave_next_sent_16 = (int32_t)(wave_next_sent_16_state);
                const int32_t xf_done_20 = (int32_t)(xf_done_20_state);
                gu_beat_v_18_state = gu_beat_v_17;
                h_slot_v_25_state = h_slot_v_24;
                q_done_13_state = q_done_12;
                scat_step_25_state = scat_step_24;
                wave_next_sent_17_state = wave_next_sent_16;
                xf_done_21_state = xf_done_20;
            }
            const int32_t gu_beat_v_18 = (int32_t)(gu_beat_v_18_state);
            const int32_t h_slot_v_25 = (int32_t)(h_slot_v_25_state);
            const int32_t q_done_13 = (int32_t)(q_done_13_state);
            const int32_t scat_step_25 = (int32_t)(scat_step_25_state);
            const int32_t wave_next_sent_17 = (int32_t)(wave_next_sent_17_state);
            const int32_t xf_done_21 = (int32_t)(xf_done_21_state);
            const bool cmp_198 = has_next_w_2 != 0;
            int32_t xf_done_26_state = 0;
            if (cmp_198) {
                const bool cmp_199 = wave_next_sent_17 == 0;
                int32_t xf_done_25_state = 0;
                if (cmp_199) {
                    const bool cmp_200 = q_done_13 < nb_tot_2;
                    int32_t xf_done_24_state = 0;
                    if (cmp_200) {
                        const int32_t n_step_4 = Min(64, nb_tot_2 - q_done_13);
                        for (int32_t bi_step_4 = 0; bi_step_4 < n_step_4; bi_step_4 += 1) {
                            const int32_t bi_4 = q_done_13 + bi_step_4;
                            const bool cmp_201 = bi_4 < nb_a_2;
                            int32_t r_cur_19_state = 0;
                            int32_t rn_24_state = 0;
                            if (cmp_201) {
                                const int32_t r_off_8 = bi_4 * 2;
                                const int32_t r_cur_17 = r_lo_a_2 + r_off_8;
                                const int32_t rn_22 = Min(2, local_a_2 - r_off_8);
                                r_cur_19_state = r_cur_17;
                                rn_24_state = rn_22;
                            } else {
                                const int32_t r_off_9 = (bi_4 - nb_a_2) * 2;
                                const int32_t r_cur_18 = r_lo_b_3 + r_off_9;
                                const int32_t rn_23 = Min(2, local_b_3 - r_off_9);
                                r_cur_19_state = r_cur_18;
                                rn_24_state = rn_23;
                            }
                            const int32_t r_cur_19 = (int32_t)(r_cur_19_state);
                            const int32_t rn_24 = (int32_t)(rn_24_state);
                            ev_s0_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_259 = ub_work.slot[1];
                            const Tensor<bfloat16_t, Position::UB> view_469 = ub_work.slot[1];
                            const GMTensor<bfloat16_t> view_470 = x_shared[(r_cur_19 * 6144)];
                            const int32_t mul_146 = rn_24 * 6144;
                            gm_to_ub_pad(view_469, view_470, 1, mul_146 * 2, 0, 0, false, 0, 4);
                            ev_s0_ready.set();
                            ev_s0_ready.wait();
                            ev_hs_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_260 = ub_work.slot[1];
                            ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                slot_260.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_24 * 24));
                            ev_s0_valid.set();
                            ev_hs_ready.set();
                            ev_hs_ready.wait();
                            const GMTensor<uint8_t> view_471 = x_shared_e4m3[(r_cur_19 * 6144)];
                            ub_to_gm_pad(view_471, shq_out_u8, 1, mul_146, 0, 0);
                            const GMTensor<uint8_t> view_472 = x_shared_scale[(r_cur_19 * 192)];
                            ub_to_gm_pad(view_472, shq_sc_2x192, 1, rn_24 * 192, 0, 0);
                            ev_hs_valid.set();
                        }
                        xf_done_24_state = xf_done_21;
                    } else {
                        const bool cmp_202 = xf_done_21 < n_xf_b;
                        int32_t xf_done_23_state = 0;
                        if (cmp_202) {
                            const int32_t n_xstep_4 = Min(0, n_xf_b - xf_done_21);
                            for (int32_t xi_step_4 = 0; xi_step_4 < n_xstep_4; xi_step_4 += 1) {
                                const int32_t xi_4 = xf_done_21 + xi_step_4;
                                const int32_t r0_5 = xf_r_lo + (xi_4 * 24);
                                const int32_t rn_25 = Min(24, xf_r_hi - r0_5);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_261 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_473 = x_flat[(r0_5 * 512)];
                                gm_to_ub_pad(slot_261, view_473, 1, (rn_25 * 512) * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_262 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mx4_288(slot_262.ptr(), xf_mx4_ub.ptr(), (int32_t)(rn_25));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_474 = x_flat_mx4[(r0_5 * 288)];
                                ub_to_gm_pad(view_474, xf_mx4_ub, 1, rn_25 * 288, 0, 0);
                                ev_hs_valid.set();
                            }
                            xf_done_23_state = xf_done_21 + n_xstep_4;
                        } else {
                            xf_done_23_state = xf_done_21;
                        }
                        xf_done_24_state = (int32_t)(xf_done_23_state);
                    }
                    const int32_t xf_done_24 = (int32_t)(xf_done_24_state);
                    VEC_READY<PIPE_MTE3>(8);
                    xf_done_25_state = xf_done_24;
                } else {
                    xf_done_25_state = xf_done_21;
                }
                xf_done_26_state = (int32_t)(xf_done_25_state);
            } else {
                xf_done_26_state = xf_done_21;
            }
            const int32_t xf_done_26 = (int32_t)(xf_done_26_state);
            gu_beat_v_19_state = gu_beat_v_18;
            h_slot_v_26_state = h_slot_v_25;
            scat_step_26_state = scat_step_25;
            xf_done_27_state = xf_done_26;
        }
        const int32_t h_slot_v_26 = (int32_t)(h_slot_v_26_state);
        const int32_t scat_step_26 = (int32_t)(scat_step_26_state);
        const int32_t xf_done_27 = (int32_t)(xf_done_27_state);
        const bool cmp_203 = (h_slot_v_26 & 1) != 0;
        int32_t h_slot_v_28_state = 0;
        if (cmp_203) {
            ev_h_valid.wait();
            ev_h_ready.set();
            ev_h_ready.wait();
            ev_h_valid.set();
            h_slot_v_28_state = h_slot_v_26 + 1;
        } else {
            h_slot_v_28_state = h_slot_v_26;
        }
        const int32_t h_slot_v_28 = (int32_t)(h_slot_v_28_state);
        PipeBarrier<PIPE_ALL>();
        h_slot_v_29_state = h_slot_v_28;
        scat_step_27_state = scat_step_26;
        xf_done_28_state = xf_done_27;
    } else {
        h_slot_v_29_state = h_slot_v_19;
        scat_step_27_state = 0;
        xf_done_28_state = xf_done_8;
    }
    const int32_t h_slot_v_29 = (int32_t)(h_slot_v_29_state);
    const int32_t scat_step_27 = (int32_t)(scat_step_27_state);
    const int32_t xf_done_28 = (int32_t)(xf_done_28_state);
    const int32_t rem_xf_b = n_xf_b - xf_done_28;
    if (rem_xf_b > 0) {
        const int32_t r_x0 = xf_r_lo + (xf_done_28 * 24);
        const int32_t rn_x0 = Min(24, xf_r_hi - r_x0);
        ev_gu_valid.wait();
        const Tensor<bfloat16_t, Position::UB> slot_263 = ub_work.get(gu_slot_v_8);
        const GMTensor<bfloat16_t> view_475 = x_flat[(r_x0 * 512)];
        gm_to_ub_pad(slot_263, view_475, 1, (rn_x0 * 512) * 2, 0, 0, false, 0, 4);
        ev_gu_ready.set();
        const int32_t sub_274 = rem_xf_b - 1;
        int32_t gu_slot_v_10_state = gu_slot_v_8;
        int32_t h_slot_v_31_state = h_slot_v_29;
        for (int32_t xb_rel = 0; xb_rel < sub_274; xb_rel += 1) {
            const int32_t gu_slot_v_carry_2 = (int32_t)(gu_slot_v_10_state);
            const int32_t h_slot_v_carry_9 = (int32_t)(h_slot_v_31_state);
            const int32_t xb = xf_done_28 + xb_rel;
            const int32_t r_nxt_1 = xf_r_lo + ((xb + 1) * 24);
            const int32_t rn_nxt_1 = Min(24, xf_r_hi - r_nxt_1);
            ev_gu_valid.wait();
            const int32_t add_272 = gu_slot_v_carry_2 + 1;
            const Tensor<bfloat16_t, Position::UB> slot_264 = ub_work.get(add_272);
            const GMTensor<bfloat16_t> view_476 = x_flat[(r_nxt_1 * 512)];
            gm_to_ub_pad(slot_264, view_476, 1, (rn_nxt_1 * 512) * 2, 0, 0, false, 0, 4);
            ev_gu_ready.set();
            const int32_t r0_6 = xf_r_lo + (xb * 24);
            const int32_t rn_26 = Min(24, xf_r_hi - r0_6);
            ev_gu_ready.wait();
            ev_h_valid.wait();
            const Tensor<bfloat16_t, Position::UB> slot_265 = ub_work.get(gu_slot_v_carry_2);
            const Tensor<uint8_t, Position::UB> slot_266 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_477 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_478 = ub_h_q.get(h_slot_v_carry_9);
            ascrip::vf_mx_quant_bf16_to_mx4_288_1(slot_265.ptr(), view_478.ptr(), (int32_t)(rn_26));
            ev_gu_valid.set();
            ev_h_ready.set();
            ev_h_ready.wait();
            const GMTensor<uint8_t> view_479 = x_flat_mx4[(r0_6 * 288)];
            const Tensor<uint8_t, Position::UB> slot_267 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_480 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_481 = ub_h_q.get(h_slot_v_carry_9);
            ub_to_gm_pad(view_479, view_481, 1, rn_26 * 288, 0, 0);
            ev_h_valid.set();
            const int32_t h_slot_v_30 = h_slot_v_carry_9 + 1;
            gu_slot_v_10_state = add_272;
            h_slot_v_31_state = h_slot_v_30;
        }
        const int32_t gu_slot_v_10 = (int32_t)(gu_slot_v_10_state);
        const int32_t h_slot_v_31 = (int32_t)(h_slot_v_31_state);
        const int32_t r_lst_1 = xf_r_lo + ((n_xf_b - 1) * 24);
        const int32_t rn_lst_1 = Min(24, xf_r_hi - r_lst_1);
        ev_gu_ready.wait();
        ev_h_valid.wait();
        const Tensor<bfloat16_t, Position::UB> slot_268 = ub_work.get(gu_slot_v_10);
        const Tensor<uint8_t, Position::UB> slot_269 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_482 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_483 = ub_h_q.get(h_slot_v_31);
        ascrip::vf_mx_quant_bf16_to_mx4_288_1(slot_268.ptr(), view_483.ptr(), (int32_t)(rn_lst_1));
        ev_gu_valid.set();
        ev_h_ready.set();
        const int32_t gu_slot_v_11 = gu_slot_v_10 + 1;
        ev_h_ready.wait();
        const GMTensor<uint8_t> view_484 = x_flat_mx4[(r_lst_1 * 288)];
        const Tensor<uint8_t, Position::UB> slot_270 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_485 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_486 = ub_h_q.get(h_slot_v_31);
        ub_to_gm_pad(view_484, view_486, 1, rn_lst_1 * 288, 0, 0);
        ev_h_valid.set();
        const int32_t h_slot_v_32 = h_slot_v_31 + 1;
        if ((gu_slot_v_11 & 1) != 0) {
            ev_gu_valid.wait();
            ev_gu_ready.set();
            ev_gu_ready.wait();
            ev_gu_valid.set();
        }
        if ((h_slot_v_32 & 1) != 0) {
            ev_h_valid.wait();
            ev_h_ready.set();
            ev_h_ready.wait();
            ev_h_valid.set();
        }
        PipeBarrier<PIPE_ALL>();
    }
    const bool cmp_207 = scat_step_27 == 0;
    int32_t scat_step_29_state = 0;
    if (cmp_207) {
        simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(), expert_offsets.ptr(), tile_base_ws.ptr(),
            tile_sched.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
            (int32_t)(T_cap));
        scat_step_29_state = 1;
    } else {
        scat_step_29_state = scat_step_27;
    }
    const int32_t scat_step_29 = (int32_t)(scat_step_29_state);
    const int32_t idiv_290 = n_route_elems / 16;
    const int32_t idiv_291 = n_route_elems % 16;
    const bool idiv_292 = idiv_291 != 0;
    const bool idiv_293 = n_route_elems < 0;
    const bool idiv_295 = idiv_293 == false;
    const bool idiv_296 = idiv_292 && idiv_295;
    const int32_t idiv_297 = (idiv_296) ? (1) : (0);
    const int32_t sc_sz_rem = idiv_290 + idiv_297;
    const int32_t sub_282 = scat_step_29 - 1;
    const int32_t mul_161 = H * 16;
    for (int32_t sc_rem = sub_282; sc_rem < mul_161; sc_rem += 1) {
        const int32_t idiv_298 = sc_rem / 16;
        const int32_t idiv_299 = sc_rem % 16;
        const bool idiv_300 = idiv_299 != 0;
        const bool idiv_301 = sc_rem < 0;
        const bool idiv_303 = idiv_301 != false;
        const bool idiv_304 = idiv_300 && idiv_303;
        const int32_t idiv_305 = (idiv_304) ? (1) : (0);
        const int32_t h_rem = idiv_298 - idiv_305;
        const int32_t sl_rem = sc_rem & 15;
        const int32_t i_lo_rem = Min(sl_rem * sc_sz_rem, n_route_elems);
        const int32_t i_hi_rem = Min(i_lo_rem + sc_sz_rem, n_route_elems);
        const bool cmp_208 = sl_rem == 0;
        int32_t is_first_rem_2_state = 0;
        if (cmp_208) {
            is_first_rem_2_state = 1;
        } else {
            is_first_rem_2_state = 0;
        }
        const int32_t is_first_rem_2 = (int32_t)(is_first_rem_2_state);
        const bool cmp_209 = i_hi_rem >= n_route_elems;
        int32_t is_last_rem_2_state = 0;
        if (cmp_209) {
            is_last_rem_2_state = 1;
        } else {
            is_last_rem_2_state = 0;
        }
        const int32_t is_last_rem_2 = (int32_t)(is_last_rem_2_state);
        if (i_lo_rem < i_hi_rem) {
            simt::launch<ascrip::simt_mx_route_scatter_slice>(256, topk_indices.ptr(), core_base.ptr(),
                expert_offsets.ptr(), row_to_sorted_pos.ptr(), sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid),
                (int32_t)(V), (int32_t)(h_rem), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(S_topk),
                (int32_t)(S_pad_topk), (int32_t)(r_s_lo), (int32_t)(i_lo_rem), (int32_t)(i_hi_rem),
                (int32_t)(is_first_rem_2), (int32_t)(is_last_rem_2), (int32_t)(VH), (int32_t)(N_cap));
        }
    }
    PipeBarrier<PIPE_ALL>();
    ALLVEC_READY<PIPE_MTE3>(5);
    ALLVEC_WAIT<PIPE_S>(5);
    DataCacheCleanAndInvalid(
        meta_out, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);
    DataCacheCleanAndInvalid(
        tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);
    VEC_READY<PIPE_MTE3>(6);
    const int32_t idiv_306 = S / V;
    const int32_t idiv_307 = S % V;
    const bool idiv_308 = idiv_307 != 0;
    const bool idiv_310 = V < 0;
    const bool idiv_311 = false == idiv_310;
    const bool idiv_312 = idiv_308 && idiv_311;
    const int32_t idiv_313 = (idiv_312) ? (1) : (0);
    const int32_t tokens_per_core = idiv_306 + idiv_313;
    const int32_t s_lo = Min(vid * tokens_per_core, S);
    const int32_t s_hi = Min((vid + 1) * tokens_per_core, S);
    const int32_t my_tokens = Max(0, s_hi - s_lo);
    const int32_t total_tiles = meta_out.load(0);
    const int32_t rem_tiles = Max(0, total_tiles - gid);
    const int32_t idiv_314 = rem_tiles / G;
    const int32_t idiv_315 = rem_tiles % G;
    const bool idiv_316 = idiv_315 != 0;
    const bool idiv_317 = rem_tiles < 0;
    const bool idiv_318 = G < 0;
    const bool idiv_319 = idiv_317 == idiv_318;
    const bool idiv_320 = idiv_316 && idiv_319;
    const int32_t idiv_321 = (idiv_320) ? (1) : (0);
    const int32_t n_my_tiles = idiv_314 + idiv_321;
    const int32_t head0_tiles = meta_out.load(3);
    const bool cmp_211 = H >= 2;
    int32_t enable_online_h0_4_state = 0;
    if (cmp_211) {
        const bool cmp_212 = head0_tiles > 0;
        int32_t enable_online_h0_3_state = 0;
        if (cmp_212) {
            const bool cmp_213 = (total_tiles - head0_tiles) >= G;
            int32_t enable_online_h0_2_state = 0;
            if (cmp_213) {
                enable_online_h0_2_state = 1;
            } else {
                enable_online_h0_2_state = 0;
            }
            enable_online_h0_3_state = (int32_t)(enable_online_h0_2_state);
        } else {
            enable_online_h0_3_state = 0;
        }
        enable_online_h0_4_state = (int32_t)(enable_online_h0_3_state);
    } else {
        enable_online_h0_4_state = 0;
    }
    const int32_t enable_online_h0_4 = (int32_t)(enable_online_h0_4_state);
    const int32_t max_12 = Max(0, head0_tiles - gid);
    const int32_t idiv_322 = max_12 / G;
    const int32_t idiv_323 = max_12 % G;
    const bool idiv_324 = idiv_323 != 0;
    const bool idiv_325 = max_12 < 0;
    const bool idiv_326 = G < 0;
    const bool idiv_327 = idiv_325 == idiv_326;
    const bool idiv_328 = idiv_324 && idiv_327;
    const int32_t idiv_329 = (idiv_328) ? (1) : (0);
    const int32_t h0_my_tiles = idiv_322 + idiv_329;
    const bool cmp_214 = n_my_tiles > 0;
    int32_t h0_ready_8_state = 0;
    int32_t h_ub_slot_22_state = 0;
    int32_t on_s_cur_3_state = 0;
    if (cmp_214) {
        if (sb == 0) {
            if (enable_online_h0_4 != 0) {
                if (h0_my_tiles == 0) {
                    ev_r_s2v.set();
                    ev_r_s2v.wait();
                    simt::launch<ascrip::simt_mx_inc_head0_done>(64, head0_done_ws.ptr());
                }
            }
        }
        const int32_t m0_g0 = tile_sched.load((gid * 4) + 2);
        const int32_t vm_g0 = tile_sched.load((gid * 4) + 3);
        const int32_t local_vm_g0 = Min(128, Max(vm_g0 - sb_row, 0));
        const int32_t x_row_base_w0 = (gid * 2) * 256;
        WAIT_CUBE<PIPE_S>(0);
        const bool cmp_218 = local_vm_g0 > 0;
        int32_t h_ub_slot_4_state = 0;
        if (cmp_218) {
            const GMTensor<int32_t> view_487 = sorted_token_row[(m0_g0 + sb_row)];
            gm_to_ub_pad(ub_idx, view_487, 1, local_vm_g0 * 4, 0, 0);
            ev_idx_ready.set();
            ev_idx_ready.wait();
            const int32_t b0_n0 = Min(64, local_vm_g0);
            ev_s0_valid.wait();
            const int32_t n_q = b0_n0 >> 2;
            for (int32_t q_i = 0; q_i < n_q; q_i += 1) {
                const int32_t dst_r = q_i * 4;
                const int32_t t0 = ub_idx.load(dst_r);
                const int32_t t1 = ub_idx.load(dst_r + 1);
                const int32_t t2 = ub_idx.load(dst_r + 2);
                const int32_t t3 = ub_idx.load(dst_r + 3);
                const Tensor<uint8_t, Position::UB> view_488 = ub_work.slot[1].as<uint8_t>()[(dst_r * 288)];
                const GMTensor<uint8_t> view_489 = x_flat_mx4[(t0 * 288)];
                gm_to_ub_pad(view_488, view_489, 1, 288, 0, 0);
                const Tensor<uint8_t, Position::UB> view_490 = ub_work.slot[1].as<uint8_t>()[((dst_r + 1) * 288)];
                const GMTensor<uint8_t> view_491 = x_flat_mx4[(t1 * 288)];
                gm_to_ub_pad(view_490, view_491, 1, 288, 0, 0);
                const Tensor<uint8_t, Position::UB> view_492 = ub_work.slot[1].as<uint8_t>()[((dst_r + 2) * 288)];
                const GMTensor<uint8_t> view_493 = x_flat_mx4[(t2 * 288)];
                gm_to_ub_pad(view_492, view_493, 1, 288, 0, 0);
                const Tensor<uint8_t, Position::UB> view_494 = ub_work.slot[1].as<uint8_t>()[((dst_r + 3) * 288)];
                const GMTensor<uint8_t> view_495 = x_flat_mx4[(t3 * 288)];
                gm_to_ub_pad(view_494, view_495, 1, 288, 0, 0);
            }
            const int32_t q_base = n_q * 4;
            const int32_t rem_r = b0_n0 - q_base;
            for (int32_t r_rem = 0; r_rem < rem_r; r_rem += 1) {
                const int32_t dst_r_1 = q_base + r_rem;
                const int32_t tok_row = ub_idx.load(dst_r_1);
                const Tensor<uint8_t, Position::UB> view_496 = ub_work.slot[1].as<uint8_t>()[(dst_r_1 * 288)];
                const GMTensor<uint8_t> view_497 = x_flat_mx4[(tok_row * 288)];
                gm_to_ub_pad(view_496, view_497, 1, 288, 0, 0);
            }
            ev_s0_ready.set();
            const int32_t add_303 = x_row_base_w0 + sb_row;
            const Tensor<uint8_t, Position::UB> slot_271 = ub_h_q.slot[0];
            const Tensor<uint8_t, Position::UB> q_view = ub_h_q.slot[0];
            const Tensor<uint8_t, Position::UB> slot_272 = ub_h_sp.slot[0];
            const Tensor<uint8_t, Position::UB> view_498 = ub_h_sp.slot[0];
            const Tensor<uint8_t, Position::UB> s_view = ub_h_sp.slot[0];
            ev_s0_ready.wait();
            ev_h_valid.wait();
            ascrip::vf_mx_split_mx4_288(s0_ub.ptr(), q_view.ptr(), s_view.ptr(), (int32_t)(b0_n0));
            ev_s0_valid.set();
            ev_h_ready.set();
            ev_h_ready.wait();
            const GMTensor<uint8_t> view_499 = x_ws[(add_303 * 256)];
            const Tensor<uint8_t, Position::UB> view_500 = ub_h_q.slot[0];
            ub_to_gm_pad(view_499, view_500, 1, b0_n0 * 256, 0, 0);
            const GMTensor<uint8_t> view_501 = x_scale_ws[(add_303 * 16)];
            const Tensor<uint8_t, Position::UB> view_502 = ub_h_sp.slot[0];
            ub_to_gm_pad(view_501, view_502, 1, b0_n0 * 16, 0, 0);
            ev_h_valid.set();
            const int32_t b1_n0 = Max(0, local_vm_g0 - 64);
            const bool cmp_219 = b1_n0 > 0;
            int32_t h_ub_slot_3_state = 0;
            if (cmp_219) {
                ev_s0_valid.wait();
                const int32_t n_q_1 = b1_n0 >> 2;
                for (int32_t q_i_1 = 0; q_i_1 < n_q_1; q_i_1 += 1) {
                    const int32_t dst_r_2 = q_i_1 * 4;
                    const int32_t src_i_1 = 64 + dst_r_2;
                    const int32_t t0_1 = ub_idx.load(src_i_1);
                    const int32_t t1_1 = ub_idx.load(src_i_1 + 1);
                    const int32_t t2_1 = ub_idx.load(src_i_1 + 2);
                    const int32_t t3_1 = ub_idx.load(src_i_1 + 3);
                    const Tensor<uint8_t, Position::UB> view_503 = ub_work.slot[1].as<uint8_t>()[(dst_r_2 * 288)];
                    const GMTensor<uint8_t> view_504 = x_flat_mx4[(t0_1 * 288)];
                    gm_to_ub_pad(view_503, view_504, 1, 288, 0, 0);
                    const Tensor<uint8_t, Position::UB> view_505 = ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 1) * 288)];
                    const GMTensor<uint8_t> view_506 = x_flat_mx4[(t1_1 * 288)];
                    gm_to_ub_pad(view_505, view_506, 1, 288, 0, 0);
                    const Tensor<uint8_t, Position::UB> view_507 = ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 2) * 288)];
                    const GMTensor<uint8_t> view_508 = x_flat_mx4[(t2_1 * 288)];
                    gm_to_ub_pad(view_507, view_508, 1, 288, 0, 0);
                    const Tensor<uint8_t, Position::UB> view_509 = ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 3) * 288)];
                    const GMTensor<uint8_t> view_510 = x_flat_mx4[(t3_1 * 288)];
                    gm_to_ub_pad(view_509, view_510, 1, 288, 0, 0);
                }
                const int32_t q_base_1 = n_q_1 * 4;
                const int32_t rem_r_1 = b1_n0 - q_base_1;
                for (int32_t r_rem_1 = 0; r_rem_1 < rem_r_1; r_rem_1 += 1) {
                    const int32_t dst_r_3 = q_base_1 + r_rem_1;
                    const int32_t tok_row_1 = ub_idx.load(64 + dst_r_3);
                    const Tensor<uint8_t, Position::UB> view_511 = ub_work.slot[1].as<uint8_t>()[(dst_r_3 * 288)];
                    const GMTensor<uint8_t> view_512 = x_flat_mx4[(tok_row_1 * 288)];
                    gm_to_ub_pad(view_511, view_512, 1, 288, 0, 0);
                }
                ev_s0_ready.set();
                const int32_t add_326 = (x_row_base_w0 + sb_row) + 64;
                const Tensor<uint8_t, Position::UB> slot_273 = ub_h_q.slot[1];
                const Tensor<uint8_t, Position::UB> q_view_1 = ub_h_q.slot[1];
                const Tensor<uint8_t, Position::UB> slot_274 = ub_h_sp.slot[1];
                const Tensor<uint8_t, Position::UB> view_513 = ub_h_sp.slot[1];
                const Tensor<uint8_t, Position::UB> s_view_1 = ub_h_sp.slot[1];
                ev_s0_ready.wait();
                ev_h_valid.wait();
                ascrip::vf_mx_split_mx4_288_1(s0_ub.ptr(), q_view_1.ptr(), s_view_1.ptr(), (int32_t)(b1_n0));
                ev_s0_valid.set();
                ev_h_ready.set();
                ev_h_ready.wait();
                const GMTensor<uint8_t> view_514 = x_ws[(add_326 * 256)];
                const Tensor<uint8_t, Position::UB> view_515 = ub_h_q.slot[1];
                ub_to_gm_pad(view_514, view_515, 1, b1_n0 * 256, 0, 0);
                const GMTensor<uint8_t> view_516 = x_scale_ws[(add_326 * 16)];
                const Tensor<uint8_t, Position::UB> view_517 = ub_h_sp.slot[1];
                ub_to_gm_pad(view_516, view_517, 1, b1_n0 * 16, 0, 0);
                ev_h_valid.set();
                h_ub_slot_3_state = 2;
            } else {
                h_ub_slot_3_state = 1;
            }
            const int32_t h_ub_slot_3 = (int32_t)(h_ub_slot_3_state);
            ev_idx_s2m2.set();
            ev_idx_s2m2.wait();
            h_ub_slot_4_state = h_ub_slot_3;
        } else {
            h_ub_slot_4_state = 0;
        }
        const int32_t h_ub_slot_4 = (int32_t)(h_ub_slot_4_state);
        VEC_READY<PIPE_MTE3>(0);
        int32_t h0_ready_7_state = 0;
        int32_t h_ub_slot_21_state = h_ub_slot_4;
        int32_t on_s_cur_2_state = s_lo;
        int32_t on_win_b_7_state = 0;
        int32_t on_win_pos_7_state = 0;
        int32_t on_win_tok_5_state = 0;
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) {
            const int32_t h0_ready_carry = (int32_t)(h0_ready_7_state);
            const int32_t h_ub_slot_carry = (int32_t)(h_ub_slot_21_state);
            const int32_t on_s_cur_carry = (int32_t)(on_s_cur_2_state);
            const int32_t on_win_b_carry = (int32_t)(on_win_b_7_state);
            const int32_t on_win_pos_carry = (int32_t)(on_win_pos_7_state);
            const int32_t on_win_tok_carry = (int32_t)(on_win_tok_5_state);
            const int32_t tid = gid + (tile_i * G);
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3);
            const int32_t add_338 = tile_i + 1;
            const bool s0_active_b = add_338 < n_my_tiles;
            const int32_t local_vm = Min(128, Max(vm_65 - sb_row, 0));
            const bool local_vm_b = local_vm > 0;
            const int32_t h_row_base_w = ((gid * 2) + (tile_i & 1)) * 1024;
            int32_t local_vm_g_2_state = 0;
            int32_t m0_g_2_state = 0;
            int32_t x_row_base_w_2_state = 0;
            if (s0_active_b) {
                const int32_t tid_g = gid + (add_338 * G);
                const int32_t m0_g_1 = tile_sched.load((tid_g * 4) + 2);
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3);
                const int32_t local_vm_g_1 = Min(128, Max(vm_g - sb_row, 0));
                const int32_t x_row_base_w_1 = ((gid * 2) + ((tile_i + 1) & 1)) * 256;
                local_vm_g_2_state = local_vm_g_1;
                m0_g_2_state = m0_g_1;
                x_row_base_w_2_state = x_row_base_w_1;
            } else {
                local_vm_g_2_state = 0;
                m0_g_2_state = 0;
                x_row_base_w_2_state = 0;
            }
            const int32_t local_vm_g_2 = (int32_t)(local_vm_g_2_state);
            const int32_t m0_g_2 = (int32_t)(m0_g_2_state);
            const int32_t x_row_base_w_2 = (int32_t)(x_row_base_w_2_state);
            const bool s0_rows_b = local_vm_g_2 > 0;
            WAIT_CUBE<PIPE_S>(2);
            if (s0_active_b) {
                if (s0_rows_b) {
                    const GMTensor<int32_t> view_824 = sorted_token_row[(m0_g_2 + sb_row)];
                    gm_to_ub_pad(ub_idx, view_824, 1, local_vm_g_2 * 4, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                }
            }
            WAIT_CUBE<PIPE_S>(1);
            if (local_vm_b) {
                const Tensor<bfloat16_t, Position::UB> g_cv0 = ub_cv_g.slot[0];
                const Tensor<bfloat16_t, Position::UB> u_cv0 = ub_cv_u.slot[0];
                const Tensor<bfloat16_t, Position::UB> view_825 = ub_cv_u.slot[0];
                const Tensor<half, Position::UB> view_826 = ub_cv_u.slot[0].as<half>();
                const Tensor<half, Position::UB> cg_cv0 = ub_cv_u.slot[0].as<half>();
                const Tensor<uint8_t, Position::UB> slot_691 = ub_h_q.get(h_ub_slot_carry);
                const Tensor<uint8_t, Position::UB> h_q_64_0 = ub_h_q.get(h_ub_slot_carry);
                ev_h_valid.wait();
                const Tensor<half, Position::UB> view_827 = ub_cv_g.slot[0].as<half>();
                const Tensor<half, Position::UB> view_828 = ub_cv_u.slot[0].as<half>();
                const Tensor<uint8_t, Position::UB> view_829 = ub_h_q.get(h_ub_slot_carry);
                ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r(view_827.ptr(), view_828.ptr(), g_cv0.ptr(), cg_cv0.ptr(),
                    inv_cv_u32_0.ptr(), view_829.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm));
            }
            VEC_READY<PIPE_V>(1);
            ev_s0_valid.wait();
            if (s0_active_b) {
                if (s0_rows_b) {
                    const int32_t b0_n = Min(64, local_vm_g_2);
                    const int32_t n_q_2 = b0_n >> 2;
                    for (int32_t q_i_2 = 0; q_i_2 < n_q_2; q_i_2 += 1) {
                        const int32_t dst_r_4 = q_i_2 * 4;
                        const int32_t t0_2 = ub_idx.load(dst_r_4);
                        const int32_t t1_2 = ub_idx.load(dst_r_4 + 1);
                        const int32_t t2_2 = ub_idx.load(dst_r_4 + 2);
                        const int32_t t3_2 = ub_idx.load(dst_r_4 + 3);
                        const Tensor<uint8_t, Position::UB> view_830 = ub_work.slot[1].as<uint8_t>()[(dst_r_4 * 288)];
                        const GMTensor<uint8_t> view_831 = x_flat_mx4[(t0_2 * 288)];
                        gm_to_ub_pad(view_830, view_831, 1, 288, 0, 0);
                        const Tensor<uint8_t, Position::UB> view_832 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r_4 + 1) * 288)];
                        const GMTensor<uint8_t> view_833 = x_flat_mx4[(t1_2 * 288)];
                        gm_to_ub_pad(view_832, view_833, 1, 288, 0, 0);
                        const Tensor<uint8_t, Position::UB> view_834 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r_4 + 2) * 288)];
                        const GMTensor<uint8_t> view_835 = x_flat_mx4[(t2_2 * 288)];
                        gm_to_ub_pad(view_834, view_835, 1, 288, 0, 0);
                        const Tensor<uint8_t, Position::UB> view_836 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r_4 + 3) * 288)];
                        const GMTensor<uint8_t> view_837 = x_flat_mx4[(t3_2 * 288)];
                        gm_to_ub_pad(view_836, view_837, 1, 288, 0, 0);
                    }
                    const int32_t q_base_2 = n_q_2 * 4;
                    const int32_t rem_r_2 = b0_n - q_base_2;
                    for (int32_t r_rem_2 = 0; r_rem_2 < rem_r_2; r_rem_2 += 1) {
                        const int32_t dst_r_5 = q_base_2 + r_rem_2;
                        const int32_t tok_row_2 = ub_idx.load(dst_r_5);
                        const Tensor<uint8_t, Position::UB> view_838 = ub_work.slot[1].as<uint8_t>()[(dst_r_5 * 288)];
                        const GMTensor<uint8_t> view_839 = x_flat_mx4[(tok_row_2 * 288)];
                        gm_to_ub_pad(view_838, view_839, 1, 288, 0, 0);
                    }
                }
            }
            ev_s0_ready.set();
            WAIT_CUBE<PIPE_S>(1);
            int32_t h_ub_slot_6_state = 0;
            if (local_vm_b) {
                const Tensor<bfloat16_t, Position::UB> g_cv1 = ub_cv_g.slot[1];
                const Tensor<bfloat16_t, Position::UB> u_cv1 = ub_cv_u.slot[1];
                const Tensor<bfloat16_t, Position::UB> view_840 = ub_cv_u.slot[1];
                const Tensor<half, Position::UB> view_841 = ub_cv_u.slot[1].as<half>();
                const Tensor<half, Position::UB> cg_cv1 = ub_cv_u.slot[1].as<half>();
                const Tensor<uint8_t, Position::UB> slot_692 = ub_h_q.get(h_ub_slot_carry);
                const Tensor<uint8_t, Position::UB> h_q_64_1 = ub_h_q.get(h_ub_slot_carry);
                const Tensor<half, Position::UB> view_842 = ub_cv_g.slot[1].as<half>();
                const Tensor<half, Position::UB> view_843 = ub_cv_u.slot[1].as<half>();
                const Tensor<uint8_t, Position::UB> view_844 = ub_h_q.get(h_ub_slot_carry)[64];
                ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r_1(view_842.ptr(), view_843.ptr(), g_cv1.ptr(), cg_cv1.ptr(),
                    inv_cv_u32_1.ptr(), view_844.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm));
                ev_h_ready.set();
                ev_h_ready.wait();
                const GMTensor<uint8_t> view_845 = h_ws[((h_row_base_w + sb_row) * 256)];
                const Tensor<uint8_t, Position::UB> slot_693 = ub_h_q.get(h_ub_slot_carry);
                const Tensor<uint8_t, Position::UB> view_846 = ub_h_q.get(h_ub_slot_carry);
                ub_to_gm_pad(view_845, view_846, local_vm, 128, 0, 128);
                ev_h_valid.set();
                h_ub_slot_6_state = h_ub_slot_carry + 1;
            } else {
                h_ub_slot_6_state = h_ub_slot_carry;
            }
            const int32_t h_ub_slot_6 = (int32_t)(h_ub_slot_6_state);
            VEC_READY<PIPE_V>(1);
            ev_s0_ready.wait();
            int32_t h_ub_slot_9_state = 0;
            if (s0_active_b) {
                WAIT_CUBE<PIPE_S>(0);
                int32_t h_ub_slot_8_state = 0;
                if (s0_rows_b) {
                    const int32_t b0_n_1 = Min(64, local_vm_g_2);
                    const int32_t add_565 = x_row_base_w_2 + sb_row;
                    const Tensor<uint8_t, Position::UB> slot_694 = ub_h_q.get(h_ub_slot_6);
                    const Tensor<uint8_t, Position::UB> q_view_2 = ub_h_q.get(h_ub_slot_6);
                    const Tensor<uint8_t, Position::UB> slot_695 = ub_h_sp.get(h_ub_slot_6);
                    const Tensor<uint8_t, Position::UB> view_847 = ub_h_sp.get(h_ub_slot_6);
                    const Tensor<uint8_t, Position::UB> s_view_2 = ub_h_sp.get(h_ub_slot_6);
                    ev_h_valid.wait();
                    ascrip::vf_mx_split_mx4_288(s0_ub.ptr(), q_view_2.ptr(), s_view_2.ptr(), (int32_t)(b0_n_1));
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const GMTensor<uint8_t> view_848 = x_ws[(add_565 * 256)];
                    const Tensor<uint8_t, Position::UB> view_849 = ub_h_q.get(h_ub_slot_6);
                    ub_to_gm_pad(view_848, view_849, 1, b0_n_1 * 256, 0, 0);
                    const GMTensor<uint8_t> view_850 = x_scale_ws[(add_565 * 16)];
                    const Tensor<uint8_t, Position::UB> view_851 = ub_h_sp.get(h_ub_slot_6);
                    ub_to_gm_pad(view_850, view_851, 1, b0_n_1 * 16, 0, 0);
                    ev_h_valid.set();
                    h_ub_slot_8_state = h_ub_slot_6 + 1;
                } else {
                    h_ub_slot_8_state = h_ub_slot_6;
                }
                h_ub_slot_9_state = (int32_t)(h_ub_slot_8_state);
            } else {
                h_ub_slot_9_state = h_ub_slot_6;
            }
            const int32_t h_ub_slot_9 = (int32_t)(h_ub_slot_9_state);
            ev_s0_valid.set();
            ev_s0_valid.wait();
            if (s0_active_b) {
                if (s0_rows_b) {
                    const int32_t b1_n = Max(0, local_vm_g_2 - 64);
                    if (b1_n > 0) {
                        const int32_t n_q_3 = b1_n >> 2;
                        for (int32_t q_i_3 = 0; q_i_3 < n_q_3; q_i_3 += 1) {
                            const int32_t dst_r_6 = q_i_3 * 4;
                            const int32_t src_i_3 = 64 + dst_r_6;
                            const int32_t t0_3 = ub_idx.load(src_i_3);
                            const int32_t t1_3 = ub_idx.load(src_i_3 + 1);
                            const int32_t t2_3 = ub_idx.load(src_i_3 + 2);
                            const int32_t t3_3 = ub_idx.load(src_i_3 + 3);
                            const Tensor<uint8_t, Position::UB> view_852 =
                                ub_work.slot[1].as<uint8_t>()[(dst_r_6 * 288)];
                            const GMTensor<uint8_t> view_853 = x_flat_mx4[(t0_3 * 288)];
                            gm_to_ub_pad(view_852, view_853, 1, 288, 0, 0);
                            const Tensor<uint8_t, Position::UB> view_854 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_6 + 1) * 288)];
                            const GMTensor<uint8_t> view_855 = x_flat_mx4[(t1_3 * 288)];
                            gm_to_ub_pad(view_854, view_855, 1, 288, 0, 0);
                            const Tensor<uint8_t, Position::UB> view_856 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_6 + 2) * 288)];
                            const GMTensor<uint8_t> view_857 = x_flat_mx4[(t2_3 * 288)];
                            gm_to_ub_pad(view_856, view_857, 1, 288, 0, 0);
                            const Tensor<uint8_t, Position::UB> view_858 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_6 + 3) * 288)];
                            const GMTensor<uint8_t> view_859 = x_flat_mx4[(t3_3 * 288)];
                            gm_to_ub_pad(view_858, view_859, 1, 288, 0, 0);
                        }
                        const int32_t q_base_3 = n_q_3 * 4;
                        const int32_t rem_r_3 = b1_n - q_base_3;
                        for (int32_t r_rem_3 = 0; r_rem_3 < rem_r_3; r_rem_3 += 1) {
                            const int32_t dst_r_7 = q_base_3 + r_rem_3;
                            const int32_t tok_row_3 = ub_idx.load(64 + dst_r_7);
                            const Tensor<uint8_t, Position::UB> view_860 =
                                ub_work.slot[1].as<uint8_t>()[(dst_r_7 * 288)];
                            const GMTensor<uint8_t> view_861 = x_flat_mx4[(tok_row_3 * 288)];
                            gm_to_ub_pad(view_860, view_861, 1, 288, 0, 0);
                        }
                    }
                }
            }
            ev_s0_ready.set();
            WAIT_CUBE<PIPE_S>(1);
            if (local_vm_b) {
                const Tensor<bfloat16_t, Position::UB> g_cv2 = ub_cv_g.slot[0];
                const Tensor<bfloat16_t, Position::UB> u_cv2 = ub_cv_u.slot[0];
                const Tensor<bfloat16_t, Position::UB> view_862 = ub_cv_u.slot[0];
                const Tensor<half, Position::UB> view_863 = ub_cv_u.slot[0].as<half>();
                const Tensor<half, Position::UB> cg_cv2 = ub_cv_u.slot[0].as<half>();
                const Tensor<uint8_t, Position::UB> slot_696 = ub_h_q.get(h_ub_slot_9);
                const Tensor<uint8_t, Position::UB> h_q_64_2 = ub_h_q.get(h_ub_slot_9);
                ev_h_valid.wait();
                const Tensor<half, Position::UB> view_864 = ub_cv_g.slot[0].as<half>();
                const Tensor<half, Position::UB> view_865 = ub_cv_u.slot[0].as<half>();
                const Tensor<uint8_t, Position::UB> view_866 = ub_h_q.get(h_ub_slot_9);
                ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r(view_864.ptr(), view_865.ptr(), g_cv2.ptr(), cg_cv2.ptr(),
                    inv_cv_u32_0.ptr(), view_866.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm));
            }
            VEC_READY<PIPE_V>(1);
            WAIT_CUBE<PIPE_S>(1);
            int32_t h_ub_slot_11_state = 0;
            if (local_vm_b) {
                const Tensor<bfloat16_t, Position::UB> g_cv3 = ub_cv_g.slot[1];
                const Tensor<bfloat16_t, Position::UB> u_cv3 = ub_cv_u.slot[1];
                const Tensor<bfloat16_t, Position::UB> view_867 = ub_cv_u.slot[1];
                const Tensor<half, Position::UB> view_868 = ub_cv_u.slot[1].as<half>();
                const Tensor<half, Position::UB> cg_cv3 = ub_cv_u.slot[1].as<half>();
                const Tensor<uint8_t, Position::UB> slot_697 = ub_h_q.get(h_ub_slot_9);
                const Tensor<uint8_t, Position::UB> h_q_64_3 = ub_h_q.get(h_ub_slot_9);
                const Tensor<half, Position::UB> view_869 = ub_cv_g.slot[1].as<half>();
                const Tensor<half, Position::UB> view_870 = ub_cv_u.slot[1].as<half>();
                const Tensor<uint8_t, Position::UB> view_871 = ub_h_q.get(h_ub_slot_9)[64];
                ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r_1(view_869.ptr(), view_870.ptr(), g_cv3.ptr(), cg_cv3.ptr(),
                    inv_cv_u32_1.ptr(), view_871.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm));
                const Tensor<uint8_t, Position::UB> slot_698 = ub_h_sp.get(h_ub_slot_9);
                const Tensor<uint32_t, Position::UB> view_872 = ub_h_sp.get(h_ub_slot_9).as<uint32_t>();
                const Tensor<uint32_t, Position::UB> view_873 = ub_h_sp.get(h_ub_slot_9).as<uint32_t>();
                ascrip::vf_mx_zip_s4_to_s16(ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(),
                    view_873.ptr(), (int32_t)(local_vm));
                ev_h_ready.set();
                ev_h_ready.wait();
                const int32_t add_587 = h_row_base_w + sb_row;
                const GMTensor<uint8_t> view_874 = h_ws[((add_587 * 256) + 128)];
                const Tensor<uint8_t, Position::UB> slot_699 = ub_h_q.get(h_ub_slot_9);
                const Tensor<uint8_t, Position::UB> view_875 = ub_h_q.get(h_ub_slot_9);
                ub_to_gm_pad(view_874, view_875, local_vm, 128, 0, 128);
                const GMTensor<uint8_t> view_876 = h_scale_ws[(add_587 * 16)];
                const Tensor<uint8_t, Position::UB> slot_700 = ub_h_sp.get(h_ub_slot_9);
                const Tensor<uint8_t, Position::UB> view_877 = ub_h_sp.get(h_ub_slot_9);
                ub_to_gm_pad(view_876, view_877, 1, local_vm * 16, 0, 0);
                ev_h_valid.set();
                h_ub_slot_11_state = h_ub_slot_9 + 1;
            } else {
                h_ub_slot_11_state = h_ub_slot_9;
            }
            const int32_t h_ub_slot_11 = (int32_t)(h_ub_slot_11_state);
            VEC_READY<PIPE_V>(1);
            ev_s0_ready.wait();
            int32_t h_ub_slot_15_state = 0;
            if (s0_active_b) {
                int32_t h_ub_slot_14_state = 0;
                if (s0_rows_b) {
                    const int32_t b1_n_1 = Max(0, local_vm_g_2 - 64);
                    const bool cmp_257 = b1_n_1 > 0;
                    int32_t h_ub_slot_13_state = 0;
                    if (cmp_257) {
                        const int32_t add_594 = (x_row_base_w_2 + sb_row) + 64;
                        const Tensor<uint8_t, Position::UB> slot_701 = ub_h_q.get(h_ub_slot_11);
                        const Tensor<uint8_t, Position::UB> q_view_3 = ub_h_q.get(h_ub_slot_11);
                        const Tensor<uint8_t, Position::UB> slot_702 = ub_h_sp.get(h_ub_slot_11);
                        const Tensor<uint8_t, Position::UB> view_878 = ub_h_sp.get(h_ub_slot_11);
                        const Tensor<uint8_t, Position::UB> s_view_3 = ub_h_sp.get(h_ub_slot_11);
                        ev_h_valid.wait();
                        ascrip::vf_mx_split_mx4_288_1(s0_ub.ptr(), q_view_3.ptr(), s_view_3.ptr(), (int32_t)(b1_n_1));
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<uint8_t> view_879 = x_ws[(add_594 * 256)];
                        const Tensor<uint8_t, Position::UB> view_880 = ub_h_q.get(h_ub_slot_11);
                        ub_to_gm_pad(view_879, view_880, 1, b1_n_1 * 256, 0, 0);
                        const GMTensor<uint8_t> view_881 = x_scale_ws[(add_594 * 16)];
                        const Tensor<uint8_t, Position::UB> view_882 = ub_h_sp.get(h_ub_slot_11);
                        ub_to_gm_pad(view_881, view_882, 1, b1_n_1 * 16, 0, 0);
                        ev_h_valid.set();
                        h_ub_slot_13_state = h_ub_slot_11 + 1;
                    } else {
                        h_ub_slot_13_state = h_ub_slot_11;
                    }
                    const int32_t h_ub_slot_13 = (int32_t)(h_ub_slot_13_state);
                    ev_idx_s2m2.set();
                    ev_idx_s2m2.wait();
                    h_ub_slot_14_state = h_ub_slot_13;
                } else {
                    h_ub_slot_14_state = h_ub_slot_11;
                }
                const int32_t h_ub_slot_14 = (int32_t)(h_ub_slot_14_state);
                VEC_READY<PIPE_MTE3>(0);
                h_ub_slot_15_state = h_ub_slot_14;
            } else {
                h_ub_slot_15_state = h_ub_slot_11;
            }
            const int32_t h_ub_slot_15 = (int32_t)(h_ub_slot_15_state);
            ev_s0_valid.set();
            const bool cmp_258 = my_tokens > 0;
            int32_t h0_ready_6_state = 0;
            if (cmp_258) {
                const bool cmp_259 = enable_online_h0_4 != 0;
                int32_t h0_ready_5_state = 0;
                if (cmp_259) {
                    const bool cmp_260 = h0_ready_carry == 0;
                    int32_t h0_ready_4_state = 0;
                    if (cmp_260) {
                        const bool cmp_261 = tile_i > h0_my_tiles;
                        int32_t h0_ready_3_state = 0;
                        if (cmp_261) {
                            ev_r_s2v.set();
                            ev_r_s2v.wait();
                            simt::launch<ascrip::simt_mx_poll_head0_done>(64, head0_done_ws.ptr(), ub_idx.ptr());
                            ev_r_v2s.set();
                            ev_r_v2s.wait();
                            const bool cmp_262 = ub_idx.load(0) >= G;
                            int32_t h0_ready_2_state = 0;
                            if (cmp_262) {
                                h0_ready_2_state = 1;
                            } else {
                                h0_ready_2_state = h0_ready_carry;
                            }
                            const int32_t h0_ready_2 = (int32_t)(h0_ready_2_state);
                            ev_idx_s2m2.set();
                            ev_idx_s2m2.wait();
                            h0_ready_3_state = h0_ready_2;
                        } else {
                            h0_ready_3_state = h0_ready_carry;
                        }
                        h0_ready_4_state = (int32_t)(h0_ready_3_state);
                    } else {
                        h0_ready_4_state = h0_ready_carry;
                    }
                    h0_ready_5_state = (int32_t)(h0_ready_4_state);
                } else {
                    h0_ready_5_state = h0_ready_carry;
                }
                h0_ready_6_state = (int32_t)(h0_ready_5_state);
            } else {
                h0_ready_6_state = h0_ready_carry;
            }
            const int32_t h0_ready_6 = (int32_t)(h0_ready_6_state);
            int32_t h_ub_slot_20_state = h_ub_slot_15;
            int32_t on_s_cur_1_state = on_s_cur_carry;
            int32_t on_win_b_6_state = on_win_b_carry;
            int32_t on_win_pos_6_state = on_win_pos_carry;
            int32_t on_win_tok_4_state = on_win_tok_carry;
            for (int32_t k4 = 1; k4 < 4; k4 += 1) {
                const int32_t h_ub_slot_carry_1 = (int32_t)(h_ub_slot_20_state);
                const int32_t on_s_cur_carry_1 = (int32_t)(on_s_cur_1_state);
                const int32_t on_win_b_carry_1 = (int32_t)(on_win_b_6_state);
                const int32_t on_win_pos_carry_1 = (int32_t)(on_win_pos_6_state);
                const int32_t on_win_tok_carry_1 = (int32_t)(on_win_tok_4_state);
                const int32_t h_row = (k4 * 256) + sb_row;
                const bool cmp_263 = h0_ready_6 != 0;
                int32_t on_win_b_4_state = 0;
                int32_t on_win_pos_4_state = 0;
                int32_t on_win_tok_3_state = 0;
                if (cmp_263) {
                    const bool cmp_264 = on_s_cur_carry_1 < s_hi;
                    int32_t on_win_b_3_state = 0;
                    int32_t on_win_pos_3_state = 0;
                    int32_t on_win_tok_2_state = 0;
                    if (cmp_264) {
                        const bool cmp_265 = on_win_pos_carry_1 >= on_win_tok_carry_1;
                        int32_t on_win_b_2_state = 0;
                        int32_t on_win_pos_2_state = 0;
                        int32_t on_win_tok_1_state = 0;
                        if (cmp_265) {
                            if (on_win_tok_carry_1 > 0) {
                                ev_idx_s2m2.set();
                                ev_idx_s2m2.wait();
                                ev_pwin_v2m2.set();
                                ev_pwin_v2m2.wait();
                            }
                            const int32_t w_on_tok = Min(96, s_hi - on_s_cur_carry_1);
                            const int32_t w_on_meta = w_on_tok * 8;
                            const int32_t mul_207 = on_s_cur_carry_1 * 8;
                            const int32_t add_597 = mul_207 + w_on_meta;
                            const GMTensor<int32_t> view_883 = row_to_sorted_pos[mul_207];
                            const int32_t mul_294 = w_on_meta * 4;
                            gm_to_ub_pad(r2s_on_ub, view_883, 1, mul_294, 0, 0);
                            const GMTensor<float> view_884 = topk_probs[mul_207];
                            gm_to_ub_pad(prob_on_ub, view_884, 1, mul_294, 0, 0);
                            ev_idx_ready.set();
                            ev_idx_ready.wait();
                            on_win_b_2_state = 0;
                            on_win_pos_2_state = 0;
                            on_win_tok_1_state = w_on_tok;
                        } else {
                            on_win_b_2_state = on_win_b_carry_1;
                            on_win_pos_2_state = on_win_pos_carry_1;
                            on_win_tok_1_state = on_win_tok_carry_1;
                        }
                        const int32_t on_win_b_2 = (int32_t)(on_win_b_2_state);
                        const int32_t on_win_pos_2 = (int32_t)(on_win_pos_2_state);
                        const int32_t on_win_tok_1 = (int32_t)(on_win_tok_1_state);
                        on_win_b_3_state = on_win_b_2;
                        on_win_pos_3_state = on_win_pos_2;
                        on_win_tok_2_state = on_win_tok_1;
                    } else {
                        on_win_b_3_state = on_win_b_carry_1;
                        on_win_pos_3_state = on_win_pos_carry_1;
                        on_win_tok_2_state = on_win_tok_carry_1;
                    }
                    const int32_t on_win_b_3 = (int32_t)(on_win_b_3_state);
                    const int32_t on_win_pos_3 = (int32_t)(on_win_pos_3_state);
                    const int32_t on_win_tok_2 = (int32_t)(on_win_tok_2_state);
                    on_win_b_4_state = on_win_b_3;
                    on_win_pos_4_state = on_win_pos_3;
                    on_win_tok_3_state = on_win_tok_2;
                } else {
                    on_win_b_4_state = on_win_b_carry_1;
                    on_win_pos_4_state = on_win_pos_carry_1;
                    on_win_tok_3_state = on_win_tok_carry_1;
                }
                const int32_t on_win_b_4 = (int32_t)(on_win_b_4_state);
                const int32_t on_win_pos_4 = (int32_t)(on_win_pos_4_state);
                const int32_t on_win_tok_3 = (int32_t)(on_win_tok_3_state);
                int32_t on_rem_2_state = 0;
                if (cmp_263) {
                    on_rem_2_state = Max(0, on_win_tok_3 - on_win_pos_4);
                } else {
                    on_rem_2_state = 0;
                }
                const int32_t on_rem_2 = (int32_t)(on_rem_2_state);
                const int32_t on_c_a = Min(3, on_rem_2);
                const int32_t on_c_b = Min(3, Max(0, on_rem_2 - 3));
                const int32_t on_c_c = Min(3, Max(0, on_rem_2 - 6));
                const int32_t on_c_d = Min(3, Max(0, on_rem_2 - 9));
                const int32_t on_c_tot = Min(12, on_rem_2);
                ev_s0_valid.wait();
                if (on_c_a > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_703 = ub_work.slot[1];
                    const int32_t mul_211 = on_win_pos_4 * 8;
                    for (int32_t t_i = 0; t_i < on_c_a; t_i += 1) {
                        const int32_t mul_212 = t_i * 8;
                        const int32_t mb = mul_211 + mul_212;
                        for (int32_t k_i = 0; k_i < 8; k_i += 1) {
                            const int32_t add_599 = mb + k_i;
                            const Tensor<int32_t, Position::UB> point_44 = ub_work.slot[0].as<int32_t>()[add_599];
                            const int64_t pos_k = (int64_t)(point_44.load(0));
                            if (pos_k >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_885 =
                                    ub_work.slot[1][((mul_212 + k_i) * 512)];
                                const GMTensor<bfloat16_t> view_886 = sorted_output[(pos_k * 512)];
                                gm_to_ub_pad(view_885, view_886, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                if (local_vm_b) {
                    const Tensor<bfloat16_t, Position::UB> g_cv0_1 = ub_cv_g.slot[0];
                    const Tensor<bfloat16_t, Position::UB> u_cv0_1 = ub_cv_u.slot[0];
                    const Tensor<bfloat16_t, Position::UB> view_887 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_888 = ub_cv_u.slot[0].as<half>();
                    const Tensor<half, Position::UB> cg_cv0_1 = ub_cv_u.slot[0].as<half>();
                    const Tensor<uint8_t, Position::UB> slot_704 = ub_h_q.get(h_ub_slot_carry_1);
                    const Tensor<uint8_t, Position::UB> h_q_64_0_1 = ub_h_q.get(h_ub_slot_carry_1);
                    ev_h_valid.wait();
                    const Tensor<half, Position::UB> view_889 = ub_cv_g.slot[0].as<half>();
                    const Tensor<half, Position::UB> view_890 = ub_cv_u.slot[0].as<half>();
                    const Tensor<uint8_t, Position::UB> view_891 = ub_h_q.get(h_ub_slot_carry_1);
                    ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r(view_889.ptr(), view_890.ptr(), g_cv0_1.ptr(),
                        cg_cv0_1.ptr(), inv_cv_u32_0.ptr(), view_891.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm));
                }
                VEC_READY<PIPE_V>(1);
                ev_s0_ready.wait();
                if (on_c_a > 0) {
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_705 = ub_work.slot[1];
                    const Tensor<float, Position::UB> view_892 = ub_work.slot[0].as<float>()[(768 + (on_win_b_4 * 24))];
                    const Tensor<int32_t, Position::UB> view_893 = ub_work.slot[0].as<int32_t>()[(on_win_b_4 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_705.ptr(), view_892.ptr(), view_893.ptr(), out_on_ub.ptr(), (int32_t)(on_c_a));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_894 = out_routed[(on_s_cur_carry_1 * H_dhead)];
                    const int32_t sub_450 = H + -1;
                    ub_to_gm_pad(view_894, out_on_ub, on_c_a, 1024, 0, (sub_450 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                ev_s0_valid.wait();
                if (on_c_b > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_706 = ub_work.slot[1];
                    const int32_t mul_214 = (on_win_pos_4 + 3) * 8;
                    for (int32_t t_i_1 = 0; t_i_1 < on_c_b; t_i_1 += 1) {
                        const int32_t mul_215 = t_i_1 * 8;
                        const int32_t mb_1 = mul_214 + mul_215;
                        for (int32_t k_i_1 = 0; k_i_1 < 8; k_i_1 += 1) {
                            const int32_t add_606 = mb_1 + k_i_1;
                            const Tensor<int32_t, Position::UB> point_45 = ub_work.slot[0].as<int32_t>()[add_606];
                            const int64_t pos_k_1 = (int64_t)(point_45.load(0));
                            if (pos_k_1 >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_895 =
                                    ub_work.slot[1][((mul_215 + k_i_1) * 512)];
                                const GMTensor<bfloat16_t> view_896 = sorted_output[(pos_k_1 * 512)];
                                gm_to_ub_pad(view_895, view_896, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                int32_t h_ub_slot_17_state = 0;
                if (local_vm_b) {
                    const Tensor<bfloat16_t, Position::UB> g_cv1_1 = ub_cv_g.slot[1];
                    const Tensor<bfloat16_t, Position::UB> u_cv1_1 = ub_cv_u.slot[1];
                    const Tensor<bfloat16_t, Position::UB> view_897 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_898 = ub_cv_u.slot[1].as<half>();
                    const Tensor<half, Position::UB> cg_cv1_1 = ub_cv_u.slot[1].as<half>();
                    const Tensor<uint8_t, Position::UB> slot_707 = ub_h_q.get(h_ub_slot_carry_1);
                    const Tensor<uint8_t, Position::UB> h_q_64_1_1 = ub_h_q.get(h_ub_slot_carry_1);
                    const Tensor<half, Position::UB> view_899 = ub_cv_g.slot[1].as<half>();
                    const Tensor<half, Position::UB> view_900 = ub_cv_u.slot[1].as<half>();
                    const Tensor<uint8_t, Position::UB> view_901 = ub_h_q.get(h_ub_slot_carry_1)[64];
                    ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r_1(view_899.ptr(), view_900.ptr(), g_cv1_1.ptr(),
                        cg_cv1_1.ptr(), inv_cv_u32_1.ptr(), view_901.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm));
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const GMTensor<uint8_t> view_902 = h_ws[((h_row_base_w + h_row) * 256)];
                    const Tensor<uint8_t, Position::UB> slot_708 = ub_h_q.get(h_ub_slot_carry_1);
                    const Tensor<uint8_t, Position::UB> view_903 = ub_h_q.get(h_ub_slot_carry_1);
                    ub_to_gm_pad(view_902, view_903, local_vm, 128, 0, 128);
                    ev_h_valid.set();
                    h_ub_slot_17_state = h_ub_slot_carry_1 + 1;
                } else {
                    h_ub_slot_17_state = h_ub_slot_carry_1;
                }
                const int32_t h_ub_slot_17 = (int32_t)(h_ub_slot_17_state);
                VEC_READY<PIPE_V>(1);
                ev_s0_ready.wait();
                if (on_c_b > 0) {
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_709 = ub_work.slot[1];
                    const int32_t and_13 = (on_win_b_4 + 1) & 31;
                    const Tensor<float, Position::UB> view_904 = ub_work.slot[0].as<float>()[(768 + (and_13 * 24))];
                    const Tensor<int32_t, Position::UB> view_905 = ub_work.slot[0].as<int32_t>()[(and_13 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_709.ptr(), view_904.ptr(), view_905.ptr(), out_on_ub.ptr(), (int32_t)(on_c_b));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_906 = out_routed[((on_s_cur_carry_1 + 3) * H_dhead)];
                    const int32_t sub_455 = H + -1;
                    ub_to_gm_pad(view_906, out_on_ub, on_c_b, 1024, 0, (sub_455 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                ev_s0_valid.wait();
                if (on_c_c > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_710 = ub_work.slot[1];
                    const int32_t mul_217 = (on_win_pos_4 + 6) * 8;
                    for (int32_t t_i_2 = 0; t_i_2 < on_c_c; t_i_2 += 1) {
                        const int32_t mul_218 = t_i_2 * 8;
                        const int32_t mb_2 = mul_217 + mul_218;
                        for (int32_t k_i_2 = 0; k_i_2 < 8; k_i_2 += 1) {
                            const int32_t add_620 = mb_2 + k_i_2;
                            const Tensor<int32_t, Position::UB> point_46 = ub_work.slot[0].as<int32_t>()[add_620];
                            const int64_t pos_k_2 = (int64_t)(point_46.load(0));
                            if (pos_k_2 >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_907 =
                                    ub_work.slot[1][((mul_218 + k_i_2) * 512)];
                                const GMTensor<bfloat16_t> view_908 = sorted_output[(pos_k_2 * 512)];
                                gm_to_ub_pad(view_907, view_908, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                if (local_vm_b) {
                    const Tensor<bfloat16_t, Position::UB> g_cv2_1 = ub_cv_g.slot[0];
                    const Tensor<bfloat16_t, Position::UB> u_cv2_1 = ub_cv_u.slot[0];
                    const Tensor<bfloat16_t, Position::UB> view_909 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_910 = ub_cv_u.slot[0].as<half>();
                    const Tensor<half, Position::UB> cg_cv2_1 = ub_cv_u.slot[0].as<half>();
                    const Tensor<uint8_t, Position::UB> slot_711 = ub_h_q.get(h_ub_slot_17);
                    const Tensor<uint8_t, Position::UB> h_q_64_2_1 = ub_h_q.get(h_ub_slot_17);
                    ev_h_valid.wait();
                    const Tensor<half, Position::UB> view_911 = ub_cv_g.slot[0].as<half>();
                    const Tensor<half, Position::UB> view_912 = ub_cv_u.slot[0].as<half>();
                    const Tensor<uint8_t, Position::UB> view_913 = ub_h_q.get(h_ub_slot_17);
                    ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r(view_911.ptr(), view_912.ptr(), g_cv2_1.ptr(),
                        cg_cv2_1.ptr(), inv_cv_u32_0.ptr(), view_913.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm));
                }
                VEC_READY<PIPE_V>(1);
                ev_s0_ready.wait();
                if (on_c_c > 0) {
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_712 = ub_work.slot[1];
                    const int32_t and_15 = (on_win_b_4 + 2) & 31;
                    const Tensor<float, Position::UB> view_914 = ub_work.slot[0].as<float>()[(768 + (and_15 * 24))];
                    const Tensor<int32_t, Position::UB> view_915 = ub_work.slot[0].as<int32_t>()[(and_15 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_712.ptr(), view_914.ptr(), view_915.ptr(), out_on_ub.ptr(), (int32_t)(on_c_c));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_916 = out_routed[((on_s_cur_carry_1 + 6) * H_dhead)];
                    const int32_t sub_459 = H + -1;
                    ub_to_gm_pad(view_916, out_on_ub, on_c_c, 1024, 0, (sub_459 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                ev_s0_valid.wait();
                if (on_c_d > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_713 = ub_work.slot[1];
                    const int32_t mul_220 = (on_win_pos_4 + 9) * 8;
                    for (int32_t t_i_3 = 0; t_i_3 < on_c_d; t_i_3 += 1) {
                        const int32_t mul_221 = t_i_3 * 8;
                        const int32_t mb_3 = mul_220 + mul_221;
                        for (int32_t k_i_3 = 0; k_i_3 < 8; k_i_3 += 1) {
                            const int32_t add_631 = mb_3 + k_i_3;
                            const Tensor<int32_t, Position::UB> point_47 = ub_work.slot[0].as<int32_t>()[add_631];
                            const int64_t pos_k_3 = (int64_t)(point_47.load(0));
                            if (pos_k_3 >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_917 =
                                    ub_work.slot[1][((mul_221 + k_i_3) * 512)];
                                const GMTensor<bfloat16_t> view_918 = sorted_output[(pos_k_3 * 512)];
                                gm_to_ub_pad(view_917, view_918, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                int32_t h_ub_slot_19_state = 0;
                if (local_vm_b) {
                    const Tensor<bfloat16_t, Position::UB> g_cv3_1 = ub_cv_g.slot[1];
                    const Tensor<bfloat16_t, Position::UB> u_cv3_1 = ub_cv_u.slot[1];
                    const Tensor<bfloat16_t, Position::UB> view_919 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_920 = ub_cv_u.slot[1].as<half>();
                    const Tensor<half, Position::UB> cg_cv3_1 = ub_cv_u.slot[1].as<half>();
                    const Tensor<uint8_t, Position::UB> slot_714 = ub_h_q.get(h_ub_slot_17);
                    const Tensor<uint8_t, Position::UB> h_q_64_3_1 = ub_h_q.get(h_ub_slot_17);
                    const Tensor<half, Position::UB> view_921 = ub_cv_g.slot[1].as<half>();
                    const Tensor<half, Position::UB> view_922 = ub_cv_u.slot[1].as<half>();
                    const Tensor<uint8_t, Position::UB> view_923 = ub_h_q.get(h_ub_slot_17)[64];
                    ascrip::vf_mx_swiglu7_mxfp4_128_f16_2r_1(view_921.ptr(), view_922.ptr(), g_cv3_1.ptr(),
                        cg_cv3_1.ptr(), inv_cv_u32_1.ptr(), view_923.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm));
                    const Tensor<uint8_t, Position::UB> slot_715 = ub_h_sp.get(h_ub_slot_17);
                    const Tensor<uint32_t, Position::UB> view_924 = ub_h_sp.get(h_ub_slot_17).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_925 = ub_h_sp.get(h_ub_slot_17).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s16(ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), ub_h_s2_u32.ptr(),
                        ub_h_s3_u32.ptr(), view_925.ptr(), (int32_t)(local_vm));
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const int32_t add_636 = h_row_base_w + h_row;
                    const GMTensor<uint8_t> view_926 = h_ws[((add_636 * 256) + 128)];
                    const Tensor<uint8_t, Position::UB> slot_716 = ub_h_q.get(h_ub_slot_17);
                    const Tensor<uint8_t, Position::UB> view_927 = ub_h_q.get(h_ub_slot_17);
                    ub_to_gm_pad(view_926, view_927, local_vm, 128, 0, 128);
                    const GMTensor<uint8_t> view_928 = h_scale_ws[(add_636 * 16)];
                    const Tensor<uint8_t, Position::UB> slot_717 = ub_h_sp.get(h_ub_slot_17);
                    const Tensor<uint8_t, Position::UB> view_929 = ub_h_sp.get(h_ub_slot_17);
                    ub_to_gm_pad(view_928, view_929, 1, local_vm * 16, 0, 0);
                    ev_h_valid.set();
                    h_ub_slot_19_state = h_ub_slot_17 + 1;
                } else {
                    h_ub_slot_19_state = h_ub_slot_17;
                }
                const int32_t h_ub_slot_19 = (int32_t)(h_ub_slot_19_state);
                VEC_READY<PIPE_V>(1);
                if (k4 == 1) {
                    VEC_READY<PIPE_MTE3>(2);
                    WAIT_CUBE<PIPE_S>(2);
                }
                ev_s0_ready.wait();
                if (on_c_d > 0) {
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_718 = ub_work.slot[1];
                    const int32_t and_17 = (on_win_b_4 + 3) & 31;
                    const Tensor<float, Position::UB> view_930 = ub_work.slot[0].as<float>()[(768 + (and_17 * 24))];
                    const Tensor<int32_t, Position::UB> view_931 = ub_work.slot[0].as<int32_t>()[(and_17 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_718.ptr(), view_930.ptr(), view_931.ptr(), out_on_ub.ptr(), (int32_t)(on_c_d));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_932 = out_routed[((on_s_cur_carry_1 + 9) * H_dhead)];
                    const int32_t sub_465 = H + -1;
                    ub_to_gm_pad(view_932, out_on_ub, on_c_d, 1024, 0, (sub_465 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                const int32_t on_s_cur = on_s_cur_carry_1 + on_c_tot;
                const int32_t on_win_pos_5 = on_win_pos_4 + on_c_tot;
                const int32_t on_win_b_5 = (on_win_b_4 + 4) & 31;
                h_ub_slot_20_state = h_ub_slot_19;
                on_s_cur_1_state = on_s_cur;
                on_win_b_6_state = on_win_b_5;
                on_win_pos_6_state = on_win_pos_5;
                on_win_tok_4_state = on_win_tok_3;
            }
            const int32_t h_ub_slot_20 = (int32_t)(h_ub_slot_20_state);
            const int32_t on_s_cur_1 = (int32_t)(on_s_cur_1_state);
            const int32_t on_win_b_6 = (int32_t)(on_win_b_6_state);
            const int32_t on_win_pos_6 = (int32_t)(on_win_pos_6_state);
            const int32_t on_win_tok_4 = (int32_t)(on_win_tok_4_state);
            VEC_READY<PIPE_MTE3>(2);
            if (enable_online_h0_4 != 0) {
                if (h0_my_tiles > 0) {
                    if (tile_i == h0_my_tiles) {
                        WAIT_CUBE<PIPE_S>(7);
                        if (sb == 0) {
                            ev_r_s2v.set();
                            ev_r_s2v.wait();
                            simt::launch<ascrip::simt_mx_inc_head0_done>(64, head0_done_ws.ptr());
                        }
                    }
                }
            }
            h0_ready_7_state = h0_ready_6;
            h_ub_slot_21_state = h_ub_slot_20;
            on_s_cur_2_state = on_s_cur_1;
            on_win_b_7_state = on_win_b_6;
            on_win_pos_7_state = on_win_pos_6;
            on_win_tok_5_state = on_win_tok_4;
        }
        const int32_t h0_ready_7 = (int32_t)(h0_ready_7_state);
        const int32_t h_ub_slot_21 = (int32_t)(h_ub_slot_21_state);
        const int32_t on_s_cur_2 = (int32_t)(on_s_cur_2_state);
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G);
        const int32_t flat_e_l = tile_sched.load(tid_l * 4);
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2);
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3);
        h0_ready_8_state = h0_ready_7;
        h_ub_slot_22_state = h_ub_slot_21;
        on_s_cur_3_state = on_s_cur_2;
    } else {
        h0_ready_8_state = 0;
        h_ub_slot_22_state = 0;
        on_s_cur_3_state = s_lo;
    }
    const int32_t h0_ready_8 = (int32_t)(h0_ready_8_state);
    const int32_t h_ub_slot_22 = (int32_t)(h_ub_slot_22_state);
    const int32_t on_s_cur_3 = (int32_t)(on_s_cur_3_state);
    WAIT_CUBE<PIPE_S>(3);
    PipeBarrier<PIPE_ALL>();
    ALLVEC_READY<PIPE_MTE3>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    PipeBarrier<PIPE_ALL>();
    if (my_tokens > 0) {
        if (enable_online_h0_4 != 0) {
            if (h0_ready_8 == 0) {
            }
        }
        const int32_t idiv_330 = vid / H;
        const int32_t idiv_331 = vid % H;
        const bool idiv_332 = idiv_331 != 0;
        const bool idiv_333 = vid < 0;
        const bool idiv_335 = idiv_333 != false;
        const bool idiv_336 = idiv_332 && idiv_335;
        const int32_t idiv_337 = (idiv_336) ? (1) : (0);
        const int32_t div = idiv_330 - idiv_337;
        const int32_t h_ep_start = vid - (div * H);
        int32_t gu_ub_slot_2_state = 0;
        int32_t h_ub_slot_24_state = h_ub_slot_22;
        for (int32_t h_i = 0; h_i < H; h_i += 1) {
            const int32_t gu_ub_slot_carry = (int32_t)(gu_ub_slot_2_state);
            const int32_t h_ub_slot_carry_2 = (int32_t)(h_ub_slot_24_state);
            const int32_t h_off_raw = h_i + h_ep_start;
            const bool cmp_368 = h_off_raw >= H;
            int32_t h_off_1_state = 0;
            if (cmp_368) {
                h_off_1_state = h_off_raw - H;
            } else {
                h_off_1_state = h_off_raw;
            }
            const int32_t h_off_1 = (int32_t)(h_off_1_state);
            const bool cmp_369 = h_off_1 == 0;
            int32_t s_ep_start_state = 0;
            if (cmp_369) {
                s_ep_start_state = on_s_cur_3;
            } else {
                s_ep_start_state = s_lo;
            }
            const int32_t s_ep_start = (int32_t)(s_ep_start_state);
            const bool cmp_370 = s_ep_start < s_hi;
            int32_t gu_ub_slot_1_state = 0;
            int32_t h_ub_slot_23_state = 0;
            if (cmp_370) {
                const int32_t h_col_off = h_off_1 * 512;
                const int32_t max_19 = Max(0, s_hi - s_ep_start);
                const int32_t idiv_338 = max_19 / 768;
                const int32_t idiv_339 = max_19 % 768;
                const bool idiv_340 = idiv_339 != 0;
                const bool idiv_341 = max_19 < 0;
                const bool idiv_343 = idiv_341 == false;
                const bool idiv_344 = idiv_340 && idiv_343;
                const int32_t idiv_345 = (idiv_344) ? (1) : (0);
                const int32_t n_ep_wins = idiv_338 + idiv_345;
                int32_t gu_s_6_state = gu_ub_slot_carry;
                int32_t h_s_15_state = h_ub_slot_carry_2;
                for (int32_t w_ep = 0; w_ep < n_ep_wins; w_ep += 1) {
                    const int32_t gu_s_carry = (int32_t)(gu_s_6_state);
                    const int32_t h_s_carry = (int32_t)(h_s_15_state);
                    const int32_t w_s0 = s_ep_start + (w_ep * 768);
                    const int32_t w_tok = Min(768, s_hi - w_s0);
                    const int32_t w_meta = w_tok * 8;
                    const int32_t mul_257 = w_s0 * 8;
                    const int32_t add_958 = mul_257 + w_meta;
                    const GMTensor<int32_t> view_1237 = row_to_sorted_pos[((h_off_1 * S_pad_topk) + mul_257)];
                    const int32_t mul_300 = w_meta * 4;
                    gm_to_ub_pad(r2s_ep_ub, view_1237, 1, mul_300, 0, 0);
                    const GMTensor<float> view_1238 = topk_probs[((h_off_1 * S_topk) + mul_257)];
                    gm_to_ub_pad(prob_ep_ub, view_1238, 1, mul_300, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                    const int32_t idiv_346 = w_tok / 3;
                    const int32_t idiv_347 = w_tok % 3;
                    const bool idiv_348 = idiv_347 != 0;
                    const bool idiv_349 = w_tok < 0;
                    const bool idiv_351 = idiv_349 != false;
                    const bool idiv_352 = idiv_348 && idiv_351;
                    const int32_t idiv_353 = (idiv_352) ? (1) : (0);
                    const int32_t n_full_w = idiv_346 - idiv_353;
                    const bool cmp_371 = n_full_w > 0;
                    int32_t gu_s_3_state = 0;
                    int32_t h_s_12_state = 0;
                    if (cmp_371) {
                        const Tensor<bfloat16_t, Position::UB> slot_1011 = ub_work.slot[(gu_s_carry & 1)];
                        ev_gu_valid.wait();
                        for (int32_t t_i_4 = 0; t_i_4 < 3; t_i_4 += 1) {
                            const int32_t mul_261 = t_i_4 * 8;
                            for (int32_t k_i_4 = 0; k_i_4 < 8; k_i_4 += 1) {
                                const int32_t add_960 = mul_261 + k_i_4;
                                const Tensor<int32_t, Position::UB> point_51 = ub_cv_g.slot[0].as<int32_t>()[add_960];
                                const int64_t pos_k_4 = (int64_t)(point_51.load(0));
                                if (pos_k_4 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_1239 =
                                        ub_work.slot[(gu_s_carry & 1)][((mul_261 + k_i_4) * 512)];
                                    const GMTensor<bfloat16_t> view_1240 = sorted_output[(pos_k_4 * 512)];
                                    gm_to_ub_pad(view_1239, view_1240, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const int32_t sub_644 = n_full_w - 1;
                        int32_t gu_s_1_state = gu_s_carry;
                        int32_t h_s_10_state = h_s_carry;
                        for (int32_t c_i = 0; c_i < sub_644; c_i += 1) {
                            const int32_t gu_s_carry_1 = (int32_t)(gu_s_1_state);
                            const int32_t h_s_carry_1 = (int32_t)(h_s_10_state);
                            const Tensor<bfloat16_t, Position::UB> slot_1012 = ub_work.slot[((gu_s_carry_1 + 1) & 1)];
                            const int32_t mul_263 = ((c_i + 1) * 3) * 8;
                            ev_gu_valid.wait();
                            for (int32_t t_i_5 = 0; t_i_5 < 3; t_i_5 += 1) {
                                const int32_t mul_264 = t_i_5 * 8;
                                const int32_t mb_5 = mul_263 + mul_264;
                                for (int32_t k_i_5 = 0; k_i_5 < 8; k_i_5 += 1) {
                                    const int32_t add_967 = mb_5 + k_i_5;
                                    const Tensor<int32_t, Position::UB> point_52 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_967];
                                    const int64_t pos_k_5 = (int64_t)(point_52.load(0));
                                    if (pos_k_5 >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_1241 =
                                            ub_work.slot[((gu_s_carry_1 + 1) & 1)][((mul_264 + k_i_5) * 512)];
                                        const GMTensor<bfloat16_t> view_1242 = sorted_output[(pos_k_5 * 512)];
                                        gm_to_ub_pad(view_1241, view_1242, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const int32_t c_cl = c_i & 255;
                            const Tensor<bfloat16_t, Position::UB> slot_1013 = ub_work.slot[(gu_s_carry_1 & 1)];
                            const Tensor<float, Position::UB> view_1243 = ub_cv_u.slot[0].as<float>()[(c_cl * 24)];
                            const Tensor<int32_t, Position::UB> view_1244 = ub_cv_g.slot[0].as<int32_t>()[(c_cl * 24)];
                            const int32_t add_972 = w_s0 + (c_i * 3);
                            const Tensor<uint8_t, Position::UB> slot_1014 = ub_h_q.slot[(h_s_carry_1 & 1)];
                            const Tensor<uint8_t, Position::UB> view_1245 = ub_h_q.slot[(h_s_carry_1 & 1)];
                            const Tensor<bfloat16_t, Position::UB> view_1246 =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>();
                            const Tensor<bfloat16_t, Position::UB> out_slot =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>();
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_mx_unpermute_3x8_512_1(
                                slot_1013.ptr(), view_1243.ptr(), view_1244.ptr(), out_slot.ptr());
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_1247 = out_routed[((add_972 * H_dhead) + h_col_off)];
                            const int32_t sub_649 = H + -1;
                            ub_to_gm_pad(view_1247, out_slot, 3, 1024, 0, (sub_649 * 512) * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_s_9 = h_s_carry_1 + 1;
                            gu_s_1_state = gu_s_carry_1 + 1;
                            h_s_10_state = h_s_9;
                        }
                        const int32_t gu_s_1 = (int32_t)(gu_s_1_state);
                        const int32_t h_s_10 = (int32_t)(h_s_10_state);
                        const int32_t last_c = n_full_w - 1;
                        const int32_t last_cl = last_c & 255;
                        const Tensor<bfloat16_t, Position::UB> slot_1015 = ub_work.slot[(gu_s_1 & 1)];
                        const Tensor<float, Position::UB> view_1248 = ub_cv_u.slot[0].as<float>()[(last_cl * 24)];
                        const Tensor<int32_t, Position::UB> view_1249 = ub_cv_g.slot[0].as<int32_t>()[(last_cl * 24)];
                        const int32_t add_975 = w_s0 + (last_c * 3);
                        const Tensor<uint8_t, Position::UB> slot_1016 = ub_h_q.slot[(h_s_10 & 1)];
                        const Tensor<uint8_t, Position::UB> view_1250 = ub_h_q.slot[(h_s_10 & 1)];
                        const Tensor<bfloat16_t, Position::UB> view_1251 = ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>();
                        const Tensor<bfloat16_t, Position::UB> out_slot_1 = ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>();
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_mx_unpermute_3x8_512_1(
                            slot_1015.ptr(), view_1248.ptr(), view_1249.ptr(), out_slot_1.ptr());
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_1252 = out_routed[((add_975 * H_dhead) + h_col_off)];
                        const int32_t sub_652 = H + -1;
                        ub_to_gm_pad(view_1252, out_slot_1, 3, 1024, 0, (sub_652 * 512) * 2, 4);
                        ev_h_valid.set();
                        const int32_t h_s_11 = h_s_10 + 1;
                        gu_s_3_state = gu_s_1 + 1;
                        h_s_12_state = h_s_11;
                    } else {
                        gu_s_3_state = gu_s_carry;
                        h_s_12_state = h_s_carry;
                    }
                    const int32_t gu_s_3 = (int32_t)(gu_s_3_state);
                    const int32_t h_s_12 = (int32_t)(h_s_12_state);
                    const int32_t mul_269 = n_full_w * 3;
                    const int32_t rem_w = w_tok - mul_269;
                    const bool cmp_374 = rem_w > 0;
                    int32_t gu_s_5_state = 0;
                    int32_t h_s_14_state = 0;
                    if (cmp_374) {
                        const int32_t tail_cl = n_full_w & 255;
                        ev_gu_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_1017 = ub_work.slot[(gu_s_3 & 1)];
                        const int32_t mul_271 = mul_269 * 8;
                        for (int32_t t_i_6 = 0; t_i_6 < rem_w; t_i_6 += 1) {
                            const int32_t mul_272 = t_i_6 * 8;
                            const int32_t mb_6 = mul_271 + mul_272;
                            for (int32_t k_i_6 = 0; k_i_6 < 8; k_i_6 += 1) {
                                const int32_t add_978 = mb_6 + k_i_6;
                                const Tensor<int32_t, Position::UB> point_53 = ub_cv_g.slot[0].as<int32_t>()[add_978];
                                const int64_t pos_k_6 = (int64_t)(point_53.load(0));
                                if (pos_k_6 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_1253 =
                                        ub_work.slot[(gu_s_3 & 1)][((mul_272 + k_i_6) * 512)];
                                    const GMTensor<bfloat16_t> view_1254 = sorted_output[(pos_k_6 * 512)];
                                    gm_to_ub_pad(view_1253, view_1254, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const Tensor<bfloat16_t, Position::UB> slot_1018 = ub_work.slot[(gu_s_3 & 1)];
                        const Tensor<float, Position::UB> view_1255 = ub_cv_u.slot[0].as<float>()[(tail_cl * 24)];
                        const Tensor<int32_t, Position::UB> view_1256 = ub_cv_g.slot[0].as<int32_t>()[(tail_cl * 24)];
                        const int32_t add_983 = w_s0 + (n_full_w * 3);
                        const Tensor<uint8_t, Position::UB> slot_1019 = ub_h_q.slot[(h_s_12 & 1)];
                        const Tensor<uint8_t, Position::UB> view_1257 = ub_h_q.slot[(h_s_12 & 1)];
                        const Tensor<bfloat16_t, Position::UB> view_1258 = ub_h_q.slot[(h_s_12 & 1)].as<bfloat16_t>();
                        const Tensor<bfloat16_t, Position::UB> out_slot_2 = ub_h_q.slot[(h_s_12 & 1)].as<bfloat16_t>();
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_mx_unpermute_3x8_512_2(
                            slot_1018.ptr(), view_1255.ptr(), view_1256.ptr(), out_slot_2.ptr(), (int32_t)(rem_w));
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_1259 = out_routed[((add_983 * H_dhead) + h_col_off)];
                        const int32_t sub_657 = H + -1;
                        ub_to_gm_pad(view_1259, out_slot_2, rem_w, 1024, 0, (sub_657 * 512) * 2, 4);
                        ev_h_valid.set();
                        const int32_t h_s_13 = h_s_12 + 1;
                        gu_s_5_state = gu_s_3 + 1;
                        h_s_14_state = h_s_13;
                    } else {
                        gu_s_5_state = gu_s_3;
                        h_s_14_state = h_s_12;
                    }
                    const int32_t gu_s_5 = (int32_t)(gu_s_5_state);
                    const int32_t h_s_14 = (int32_t)(h_s_14_state);
                    ev_idx_s2m2.set();
                    ev_idx_s2m2.wait();
                    ev_pwin_v2m2.set();
                    ev_pwin_v2m2.wait();
                    gu_s_6_state = gu_s_5;
                    h_s_15_state = h_s_14;
                }
                const int32_t gu_s_6 = (int32_t)(gu_s_6_state);
                const int32_t h_s_15 = (int32_t)(h_s_15_state);
                gu_ub_slot_1_state = gu_s_6;
                h_ub_slot_23_state = h_s_15;
            } else {
                gu_ub_slot_1_state = gu_ub_slot_carry;
                h_ub_slot_23_state = h_ub_slot_carry_2;
            }
            const int32_t gu_ub_slot_1 = (int32_t)(gu_ub_slot_1_state);
            const int32_t h_ub_slot_23 = (int32_t)(h_ub_slot_23_state);
            gu_ub_slot_2_state = gu_ub_slot_1;
            h_ub_slot_24_state = h_ub_slot_23;
        }
    }
    WAIT_CUBE<PIPE_S>(0);
    WAIT_CUBE<PIPE_S>(0);
    WAIT_CUBE<PIPE_S>(2);
    WAIT_CUBE<PIPE_S>(2);
    WAIT_CUBE<PIPE_S>(2);
    WAIT_CUBE<PIPE_S>(2);
    return;
}

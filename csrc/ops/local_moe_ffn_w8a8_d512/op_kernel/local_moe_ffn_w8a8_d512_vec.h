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
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0 + 8192)), 0, NORM);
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
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0 + 8320)), 0, NORM);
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
            vector_f32 add_4;
            vadds(add_4, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re0;
            vdiv(re0, ue0, add_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_5;
            vadds(add_5, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro0;
            vdiv(ro0, uo0, add_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_6;
            vadds(add_6, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re1;
            vdiv(re1, ue1, add_6, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_7;
            vadds(add_7, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro1;
            vdiv(ro1, uo1, add_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0 + 4096)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f0 + 4160)), 0, NORM_B32, pset_b8(PAT_ALL));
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
        vector_u32 add_13;
        vadds(add_13, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right;
        vshrs(shift_right, add_13, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_8;
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e0;
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1;
        vector_u32 add_14;
        vadds(add_14, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_1;
        vshrs(shift_right_1, add_14, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_9;
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e1;
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2;
        vector_u32 add_15;
        vadds(add_15, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_2;
        vshrs(shift_right_2, add_15, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_10;
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e2;
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3;
        vector_u32 add_16;
        vadds(add_16, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_3;
        vshrs(shift_right_3, add_16, 23, pset_b8(PAT_ALL), MODE_ZEROING);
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
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8 + 4096)), 0, NORM);
            vector_f32 vo0;
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_10 = mul_8 + 64;
            vector_f32 load_6;
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM);
            vector_f32 ve1;
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_7;
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_8 + 4160)), 0, NORM);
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
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0 + 8192)), 0, NORM);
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
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0 + 8320)), 0, NORM);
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
            vector_f32 add_4;
            vadds(add_4, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re0;
            vdiv(re0, ue0, add_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_5;
            vadds(add_5, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro0;
            vdiv(ro0, uo0, add_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_6;
            vadds(add_6, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re1;
            vdiv(re1, ue1, add_6, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_7;
            vadds(add_7, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro1;
            vdiv(ro1, uo1, add_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0 + 4096)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f0 + 4160)), 0, NORM_B32, pset_b8(PAT_ALL));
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
        vector_u32 add_13;
        vadds(add_13, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right;
        vshrs(shift_right, add_13, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_8;
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e0;
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1;
        vector_u32 add_14;
        vadds(add_14, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_1;
        vshrs(shift_right_1, add_14, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_9;
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e1;
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2;
        vector_u32 add_15;
        vadds(add_15, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_2;
        vshrs(shift_right_2, add_15, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_10;
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e2;
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3;
        vector_u32 add_16;
        vadds(add_16, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_3;
        vshrs(shift_right_3, add_16, 23, pset_b8(PAT_ALL), MODE_ZEROING);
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
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8 + 4096)), 0, NORM);
            vector_f32 vo0;
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_10 = mul_8 + 64;
            vector_f32 load_6;
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM);
            vector_f32 ve1;
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_7;
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_8 + 4160)), 0, NORM);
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

__aicore__ inline void vf_mx_zero_i32_1(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z;
        vbr(z, (int32_t)(0));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx8_544(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_mx_u16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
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
                const int32_t row_out_u16 = r * 272;
                const int32_t row_out_u8 = r * 544;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM);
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
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM);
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
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 64, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13;
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e01_u32;
                vsel(e01_u32, reinterpret_8, broadcast_13, m_lo1);
                vector_bf16 x2;
                vlds(x2, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 256)), 0, NORM);
                vector_u16 &reinterpret_10 = (vector_u16 &)x2;
                vector_u16 bitwise_and_2;
                vand(bitwise_and_2, reinterpret_10, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_2;
                vcgmax(cgmax_2, bitwise_and_2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg2 = (vector_bf16 &)cgmax_2;
                vector_f32 cast_12;
                vcvt(cast_12, cg2, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_13;
                vcvt(cast_13, cg2, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm2;
                vmax(vm2, cast_12, cast_13, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_6;
                vmuls(mul_6, vm2, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_11 = (vector_u32 &)mul_6;
                vector_u32 add_5;
                vadds(add_5, reinterpret_11, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_2;
                vshrs(shift_right_2, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_3;
                vmaxs(max_3, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e2;
                vmins(e2, max_3, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_2;
                vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_2;
                vshls(shift_left_2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_12 = (vector_f32 &)shift_left_2;
                vector_f32 inv2;
                vselr((vector_u32 &)inv2, (vector_u32 &)reinterpret_12, (vector_u32 &)idx_div16);
                vector_f32 cast_14;
                vcvt(cast_14, x2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_7;
                vmul(mul_7, cast_14, inv2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_15;
                vcvt(cast_15, mul_7, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe2 = (vector_u8 &)cast_15;
                vector_f32 cast_16;
                vcvt(cast_16, x2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_8;
                vmul(mul_8, cast_16, inv2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_17;
                vcvt(cast_17, mul_8, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo2 = (vector_u8 &)cast_17;
                vector_u8 bitwise_or_2;
                vor(bitwise_or_2, qe2, qo2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_13 = (vector_u16 &)bitwise_or_2;
                vsts((vector_u16 &)reinterpret_13, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 128, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_2;
                vpack(pack_2, e2, LOWER);
                vector_u8 e2_u8;
                vpack(e2_u8, pack_2, LOWER);
                vector_u32 &reinterpret_14 = (vector_u32 &)e2_u8;
                vector_u32 broadcast_20;
                vdup(broadcast_20, reinterpret_14, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e012_u32;
                vsel(e012_u32, e01_u32, broadcast_20, m_lo2);
                vector_bf16 x3;
                vlds(x3, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 384)), 0, NORM);
                vector_u16 &reinterpret_15 = (vector_u16 &)x3;
                vector_u16 bitwise_and_3;
                vand(bitwise_and_3, reinterpret_15, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_3;
                vcgmax(cgmax_3, bitwise_and_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg3 = (vector_bf16 &)cgmax_3;
                vector_f32 cast_18;
                vcvt(cast_18, cg3, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_19;
                vcvt(cast_19, cg3, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm3;
                vmax(vm3, cast_18, cast_19, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_9;
                vmuls(mul_9, vm3, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_16 = (vector_u32 &)mul_9;
                vector_u32 add_8;
                vadds(add_8, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_3;
                vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_4;
                vmaxs(max_4, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e3;
                vmins(e3, max_4, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_3;
                vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_3;
                vshls(shift_left_3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_17 = (vector_f32 &)shift_left_3;
                vector_f32 inv3;
                vselr((vector_u32 &)inv3, (vector_u32 &)reinterpret_17, (vector_u32 &)idx_div16);
                vector_f32 cast_20;
                vcvt(cast_20, x3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_10;
                vmul(mul_10, cast_20, inv3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_21;
                vcvt(cast_21, mul_10, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe3 = (vector_u8 &)cast_21;
                vector_f32 cast_22;
                vcvt(cast_22, x3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_11;
                vmul(mul_11, cast_22, inv3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_23;
                vcvt(cast_23, mul_11, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo3 = (vector_u8 &)cast_23;
                vector_u8 bitwise_or_3;
                vor(bitwise_or_3, qe3, qo3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_18 = (vector_u16 &)bitwise_or_3;
                vsts((vector_u16 &)reinterpret_18, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 192, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_3;
                vpack(pack_3, e3, LOWER);
                vector_u8 e3_u8;
                vpack(e3_u8, pack_3, LOWER);
                vector_u32 &reinterpret_19 = (vector_u32 &)e3_u8;
                vector_u32 broadcast_27;
                vdup(broadcast_27, reinterpret_19, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e16_u32;
                vsel(e16_u32, e012_u32, broadcast_27, m_lo3);
                vector_u8 &reinterpret_20 = (vector_u8 &)e16_u32;
                vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out_u8 + 512)), 0, NORM_B8,
                    m_32_u8);
            }
        }
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx8_544_1(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_mx_u16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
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
                const int32_t row_out_u16 = r * 272;
                const int32_t row_out_u8 = r * 544;
                vector_bf16 x0;
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM);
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
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack;
                vpack(pack, e0, LOWER);
                vector_u8 e0_u8;
                vpack(e0_u8, pack, LOWER);
                vector_bf16 x1;
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM);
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
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 64, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_1;
                vpack(pack_1, e1, LOWER);
                vector_u8 e1_u8;
                vpack(e1_u8, pack_1, LOWER);
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8;
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13;
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e01_u32;
                vsel(e01_u32, reinterpret_8, broadcast_13, m_lo1);
                vector_bf16 x2;
                vlds(x2, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 256)), 0, NORM);
                vector_u16 &reinterpret_10 = (vector_u16 &)x2;
                vector_u16 bitwise_and_2;
                vand(bitwise_and_2, reinterpret_10, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_2;
                vcgmax(cgmax_2, bitwise_and_2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg2 = (vector_bf16 &)cgmax_2;
                vector_f32 cast_12;
                vcvt(cast_12, cg2, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_13;
                vcvt(cast_13, cg2, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm2;
                vmax(vm2, cast_12, cast_13, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_6;
                vmuls(mul_6, vm2, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_11 = (vector_u32 &)mul_6;
                vector_u32 add_5;
                vadds(add_5, reinterpret_11, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_2;
                vshrs(shift_right_2, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_3;
                vmaxs(max_3, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e2;
                vmins(e2, max_3, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_2;
                vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_2;
                vshls(shift_left_2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_12 = (vector_f32 &)shift_left_2;
                vector_f32 inv2;
                vselr((vector_u32 &)inv2, (vector_u32 &)reinterpret_12, (vector_u32 &)idx_div16);
                vector_f32 cast_14;
                vcvt(cast_14, x2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_7;
                vmul(mul_7, cast_14, inv2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_15;
                vcvt(cast_15, mul_7, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe2 = (vector_u8 &)cast_15;
                vector_f32 cast_16;
                vcvt(cast_16, x2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_8;
                vmul(mul_8, cast_16, inv2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_17;
                vcvt(cast_17, mul_8, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo2 = (vector_u8 &)cast_17;
                vector_u8 bitwise_or_2;
                vor(bitwise_or_2, qe2, qo2, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_13 = (vector_u16 &)bitwise_or_2;
                vsts((vector_u16 &)reinterpret_13, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 128, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_2;
                vpack(pack_2, e2, LOWER);
                vector_u8 e2_u8;
                vpack(e2_u8, pack_2, LOWER);
                vector_u32 &reinterpret_14 = (vector_u32 &)e2_u8;
                vector_u32 broadcast_20;
                vdup(broadcast_20, reinterpret_14, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e012_u32;
                vsel(e012_u32, e01_u32, broadcast_20, m_lo2);
                vector_bf16 x3;
                vlds(x3, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 384)), 0, NORM);
                vector_u16 &reinterpret_15 = (vector_u16 &)x3;
                vector_u16 bitwise_and_3;
                vand(bitwise_and_3, reinterpret_15, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 cgmax_3;
                vcgmax(cgmax_3, bitwise_and_3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_bf16 &cg3 = (vector_bf16 &)cgmax_3;
                vector_f32 cast_18;
                vcvt(cast_18, cg3, m_vl8_bf, PART_EVEN, MODE_ZEROING);
                vector_f32 cast_19;
                vcvt(cast_19, cg3, m_vl8_bf, PART_ODD, MODE_ZEROING);
                vector_f32 vm3;
                vmax(vm3, cast_18, cast_19, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 mul_9;
                vmuls(mul_9, vm3, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 &reinterpret_16 = (vector_u32 &)mul_9;
                vector_u32 add_8;
                vadds(add_8, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_right_3;
                vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 max_4;
                vmaxs(max_4, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 e3;
                vmins(e3, max_4, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 sub_3;
                vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u32 shift_left_3;
                vshls(shift_left_3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f32 &reinterpret_17 = (vector_f32 &)shift_left_3;
                vector_f32 inv3;
                vselr((vector_u32 &)inv3, (vector_u32 &)reinterpret_17, (vector_u32 &)idx_div16);
                vector_f32 cast_20;
                vcvt(cast_20, x3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
                vector_f32 mul_10;
                vmul(mul_10, cast_20, inv3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_21;
                vcvt(cast_21, mul_10, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING);
                vector_u8 &qe3 = (vector_u8 &)cast_21;
                vector_f32 cast_22;
                vcvt(cast_22, x3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING);
                vector_f32 mul_11;
                vmul(mul_11, cast_22, inv3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_f8e4m3 cast_23;
                vcvt(cast_23, mul_11, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);
                vector_u8 &qo3 = (vector_u8 &)cast_23;
                vector_u8 bitwise_or_3;
                vor(bitwise_or_3, qe3, qo3, pset_b8(PAT_ALL), MODE_ZEROING);
                vector_u16 &reinterpret_18 = (vector_u16 &)bitwise_or_3;
                vsts((vector_u16 &)reinterpret_18, (__ubuf__ uint16_t *)dst_mx_u16, row_out_u16 + 192, PK_B32,
                    pset_b8(PAT_ALL));
                vector_u16 pack_3;
                vpack(pack_3, e3, LOWER);
                vector_u8 e3_u8;
                vpack(e3_u8, pack_3, LOWER);
                vector_u32 &reinterpret_19 = (vector_u32 &)e3_u8;
                vector_u32 broadcast_27;
                vdup(broadcast_27, reinterpret_19, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);
                vector_u32 e16_u32;
                vsel(e16_u32, e012_u32, broadcast_27, m_lo3);
                vector_u8 &reinterpret_20 = (vector_u8 &)e16_u32;
                vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out_u8 + 512)), 0, NORM_B8,
                    m_32_u8);
            }
        }
    }
}

__aicore__ inline void vf_mx_split_mx8_544(
    __ubuf__ uint8_t *src_mx_u8, __ubuf__ uint8_t *dst_q_u8, __ubuf__ uint8_t *dst_s_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        vector_bool m_32_u8 = pset_b8(PAT_ALL);
        uint32_t m_32_u8_count = 32U;
        m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
        vector_align s_state;
        __ubuf__ uint8_t *s_cur = dst_s_u8;
        for (uint16_t r = 0; r < n_rows; r += 1) {
            const int32_t mul = r * 544;
            vector_u8 q0;
            vlds((vector_u8 &)q0, (__ubuf__ uint8_t *)src_mx_u8, mul, NORM);
            vector_u8 q1;
            vlds((vector_u8 &)q1, (__ubuf__ uint8_t *)src_mx_u8, mul + 256, NORM);
            const int32_t mul_2 = r * 512;
            vsts((vector_u8 &)q0, (__ubuf__ uint8_t *)(dst_q_u8 + (mul_2)), 0, NORM_B8, pset_b8(PAT_ALL));
            vsts((vector_u8 &)q1, (__ubuf__ uint8_t *)(dst_q_u8 + (mul_2 + 256)), 0, NORM_B8, pset_b8(PAT_ALL));
            vector_u8 s;
            vlds((vector_u8 &)s, (__ubuf__ uint8_t *)src_mx_u8, mul + 512, NORM);
            vand((vector_u8 &)s, (vector_u8 &)s, (vector_u8 &)s, m_32_u8, MODE_ZEROING);
            vstus(s_state, (uint32_t)(16), (vector_u8 &)s, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
        }
        vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp8_64_pair_half_2(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ float *g_f32, __ubuf__ float *u_f32, __ubuf__ float *cg_buf, __ubuf__ float *inv_buf,
    __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t g_row_off, int32_t u_row_off, int32_t half_idx,
    int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64);
        const int32_t g_b_base = g_row_off * 128;
        const int32_t u_b_base = u_row_off * 128;
        const int32_t g_f_base = g_row_off * 64;
        const int32_t u_f_base = u_row_off * 64;
        const int32_t cu = half_idx * 64;
        vector_bool m_vl8_f32 = pset_b32(PAT_VL8);
        const int32_t idiv_43 = rows + 1;
        const int32_t ceil_div = idiv_43 / 2;
        for (uint16_t p = 0; p < ceil_div; p += 1) {
            const int32_t off_b0 = p * 256;
            const int32_t off_b1 = off_b0 + 128;
            const int32_t off_f0 = p * 128;
            const int32_t off_f1 = off_f0 + 64;
            vector_bf16 load;
            vlds(load, (__ubuf__ bfloat16_t *)(g_bf16 + (g_b_base + off_b0)), 0, NORM);
            vector_bf16 min_1;
            vmins(min_1, load, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g0;
            vmaxs(g0, min_1, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_1;
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (u_b_base + off_b0)), 0, NORM);
            vector_bf16 min_2;
            vmins(min_2, load_1, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u0;
            vmaxs(u0, min_2, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_2;
            vlds(load_2, (__ubuf__ bfloat16_t *)(g_bf16 + (g_b_base + off_b1)), 0, NORM);
            vector_bf16 min_3;
            vmins(min_3, load_2, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 g1;
            vmaxs(g1, min_3, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 load_3;
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (u_b_base + off_b1)), 0, NORM);
            vector_bf16 min_4;
            vmins(min_4, load_3, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 u1;
            vmaxs(u1, min_4, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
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
            vector_f32 add_4;
            vadds(add_4, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re0;
            vdiv(re0, ue0, add_4, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_5;
            vadds(add_5, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro0;
            vdiv(ro0, uo0, add_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_6;
            vadds(add_6, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 re1;
            vdiv(re1, ue1, add_6, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 add_7;
            vadds(add_7, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 ro1;
            vdiv(ro1, uo1, add_7, pset_b8(PAT_ALL), MODE_ZEROING);
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (g_f_base + off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (u_f_base + off_f0)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (g_f_base + off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (u_f_base + off_f1)), 0, NORM_B32, pset_b8(PAT_ALL));
            vector_f32 abs_;
            vabs(abs_, re0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_1;
            vabs(abs_1, ro0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_5;
            vmax(max_5, abs_, abs_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg0;
            vcgmax(cg0, max_5, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_2;
            vabs(abs_2, re1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 abs_3;
            vabs(abs_3, ro1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 max_6;
            vmax(max_6, abs_2, abs_3, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 cg1;
            vcgmax(cg1, max_6, pset_b8(PAT_ALL), MODE_ZEROING);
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
        vector_f32 max_7;
        vmax(max_7, reinterpret_8, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm0;
        vmuls(vm0, max_7, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_10 = (vector_f32 &)deinterleave_2;
        vector_f32 &reinterpret_11 = (vector_f32 &)deinterleave_3;
        vector_f32 max_8;
        vmax(max_8, reinterpret_10, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm1;
        vmuls(vm1, max_8, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_12 = (vector_f32 &)deinterleave_4;
        vector_f32 &reinterpret_13 = (vector_f32 &)deinterleave_5;
        vector_f32 max_9;
        vmax(max_9, reinterpret_12, reinterpret_13, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm2;
        vmuls(vm2, max_9, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 &reinterpret_14 = (vector_f32 &)deinterleave_6;
        vector_f32 &reinterpret_15 = (vector_f32 &)deinterleave_7;
        vector_f32 max_10;
        vmax(max_10, reinterpret_14, reinterpret_15, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_f32 vm3;
        vmuls(vm3, max_10, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_16 = (vector_u32 &)vm0;
        vector_u32 add_13;
        vadds(add_13, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right;
        vshrs(shift_right, add_13, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_11;
        vmaxs(max_11, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e0;
        vmins(e0, max_11, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1;
        vector_u32 add_14;
        vadds(add_14, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_1;
        vshrs(shift_right_1, add_14, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_12;
        vmaxs(max_12, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e1;
        vmins(e1, max_12, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2;
        vector_u32 add_15;
        vadds(add_15, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_2;
        vshrs(shift_right_2, add_15, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_13;
        vmaxs(max_13, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e2;
        vmins(e2, max_13, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3;
        vector_u32 add_16;
        vadds(add_16, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 shift_right_3;
        vshrs(shift_right_3, add_16, 23, pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 max_14;
        vmaxs(max_14, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING);
        vector_u32 e3;
        vmins(e3, max_14, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING);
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
            vlds(load_4, (__ubuf__ float *)(g_f32 + (g_f_base + mul_8)), 0, NORM);
            vector_f32 ve0;
            vmul(ve0, load_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_5;
            vlds(load_5, (__ubuf__ float *)(u_f32 + (u_f_base + mul_8)), 0, NORM);
            vector_f32 vo0;
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING);
            const int32_t mul_10 = mul_8 + 64;
            vector_f32 load_6;
            vlds(load_6, (__ubuf__ float *)(g_f32 + (g_f_base + mul_10)), 0, NORM);
            vector_f32 ve1;
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 load_7;
            vlds(load_7, (__ubuf__ float *)(u_f32 + (u_f_base + mul_10)), 0, NORM);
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
            vsts((vector_u16 &)reinterpret_26, (__ubuf__ uint16_t *)dst_q_u16, mul_12 + cu, PK_B32, pset_b8(PAT_ALL));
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
            vsts((vector_u16 &)reinterpret_29, (__ubuf__ uint16_t *)dst_q_u16, mul_13 + cu, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_mx_split_mx8_544_1(
    __ubuf__ uint8_t *src_mx_u8, __ubuf__ uint8_t *dst_q_u8, __ubuf__ uint8_t *dst_s_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 32);
        vector_bool m_32_u8 = pset_b8(PAT_ALL);
        uint32_t m_32_u8_count = 32U;
        m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE);
        vector_align s_state;
        __ubuf__ uint8_t *s_cur = dst_s_u8;
        for (uint16_t r = 0; r < rows; r += 1) {
            const int32_t mul = r * 544;
            vector_u8 q0;
            vlds((vector_u8 &)q0, (__ubuf__ uint8_t *)src_mx_u8, mul, NORM);
            vector_u8 q1;
            vlds((vector_u8 &)q1, (__ubuf__ uint8_t *)src_mx_u8, mul + 256, NORM);
            const int32_t mul_2 = r * 512;
            vsts((vector_u8 &)q0, (__ubuf__ uint8_t *)(dst_q_u8 + (mul_2)), 0, NORM_B8, pset_b8(PAT_ALL));
            vsts((vector_u8 &)q1, (__ubuf__ uint8_t *)(dst_q_u8 + (mul_2 + 256)), 0, NORM_B8, pset_b8(PAT_ALL));
            vector_u8 s;
            vlds((vector_u8 &)s, (__ubuf__ uint8_t *)src_mx_u8, mul + 512, NORM);
            vand((vector_u8 &)s, (vector_u8 &)s, (vector_u8 &)s, m_32_u8, MODE_ZEROING);
            vstus(s_state, (uint32_t)(16), (vector_u8 &)s, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE);
        }
        vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE);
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

__aicore__ inline void vf_mx_unpermute_3x8_512_1(__ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk,
    __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 3);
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
                vsts(
                    (vector_u16 &)reinterpret_11, (__ubuf__ uint16_t *)(out_buf + (r3)), 0, NORM_B16, pset_b8(PAT_ALL));
            }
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

__aicore__ inline void local_moe_ffn_w8a8_vec(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_e4m3_, GM_ADDR x_shared_scale_, GM_ADDR x_flat_mx8_,
    GM_ADDR sorted_token_row_, GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_,
    GM_ADDR out_shared_, int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S,
    int32_t E_per_h, int32_t Eh_pad, int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap,
    int32_t T_cap, int32_t H_dhead, int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1,
    int32_t M2, int32_t M_max, int32_t SH_H_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, GM_ADDR workspace) {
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
    GMTensor<uint8_t> x_flat_mx8((__gm__ uint8_t *)x_flat_mx8_);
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
    const Buff<uint8_t, Position::UB, 4> ub_h_s((uint64_t)(180736), (uint64_t)(512));
    const Buff<uint8_t, Position::UB, 2> ub_h_q((uint64_t)(182784), (uint64_t)(16384));
    const Buff<uint8_t, Position::UB, 2> ub_h_sp((uint64_t)(215552), (uint64_t)(2048));
    const Tensor<bfloat16_t, Position::UB> slot_6 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view = ub_work.slot[0][9216];
    const Tensor<float, Position::UB> view_1 = ub_work.slot[0].as<float>()[4608];
    const Tensor<float, Position::UB> view_2 = ub_work.slot[0].as<float>()[4608];
    const Tensor<float, Position::UB> sh_cg_ub = ub_work.slot[0].as<float>()[4608];
    const Tensor<bfloat16_t, Position::UB> slot_7 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_3 = ub_work.slot[0][10752];
    const Tensor<float, Position::UB> view_4 = ub_work.slot[0].as<float>()[5376];
    const Tensor<float, Position::UB> sh_inv_ub = ub_work.slot[0].as<float>()[5376];
    const Tensor<bfloat16_t, Position::UB> slot_8 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_5 = ub_work.slot[0];
    const Tensor<int32_t, Position::UB> view_6 = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> route_ub = ub_work.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_9 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_7 = ub_work.slot[0][512];
    const Tensor<int32_t, Position::UB> view_8 = ub_work.slot[0].as<int32_t>()[256];
    const Tensor<int32_t, Position::UB> eo_ub = ub_work.slot[0].as<int32_t>()[256];
    const Tensor<bfloat16_t, Position::UB> slot_10 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_9 = ub_work.slot[1];
    const Tensor<int32_t, Position::UB> view_10 = ub_work.slot[1].as<int32_t>();
    const Tensor<int32_t, Position::UB> tb_ub = ub_work.slot[1].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_11 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_11 = ub_work.slot[0][2560];
    const Tensor<uint16_t, Position::UB> view_12 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<uint16_t, Position::UB> shq_out_u16 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<bfloat16_t, Position::UB> slot_12 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_13 = ub_work.slot[0][2560];
    const Tensor<uint8_t, Position::UB> view_14 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> shq_out_u8 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<bfloat16_t, Position::UB> slot_13 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_15 = ub_work.slot[0][8704];
    const Tensor<uint8_t, Position::UB> view_16 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_17 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> shq_sc_48x8 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<bfloat16_t, Position::UB> slot_14 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_18 = ub_work.slot[0][8704];
    const Tensor<uint8_t, Position::UB> view_19 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_20 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> view_21 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<uint8_t, Position::UB> shq_sc_2x192 = ub_work.slot[0].as<uint8_t>()[17408];
    const Tensor<bfloat16_t, Position::UB> slot_15 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_22 = ub_work.slot[0][2560];
    const Tensor<uint8_t, Position::UB> view_23 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> view_24 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> view_25 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<uint8_t, Position::UB> xf_mx8_u8 = ub_work.slot[0].as<uint8_t>()[5120];
    const Tensor<bfloat16_t, Position::UB> slot_16 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_26 = ub_work.slot[0][2560];
    const Tensor<uint16_t, Position::UB> view_27 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<uint16_t, Position::UB> view_28 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<uint16_t, Position::UB> view_29 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<uint16_t, Position::UB> xf_mx8_u16 = ub_work.slot[0].as<uint16_t>()[2560];
    const Tensor<bfloat16_t, Position::UB> slot_17 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_30 = ub_work.slot[1];
    const Tensor<uint8_t, Position::UB> view_31 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> view_32 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> view_33 = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> s0_ub = ub_work.slot[1].as<uint8_t>();
    const Tensor<uint8_t, Position::UB> ub_h_s0 = ub_h_s.slot[0];
    const Tensor<uint8_t, Position::UB> ub_h_s1 = ub_h_s.slot[1];
    const Tensor<uint8_t, Position::UB> ub_h_s2 = ub_h_s.slot[2];
    const Tensor<uint8_t, Position::UB> ub_h_s3 = ub_h_s.slot[3];
    const Tensor<uint32_t, Position::UB> view_34 = ub_h_s.slot[0].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s0_u32 = ub_h_s.slot[0].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_35 = ub_h_s.slot[1].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s1_u32 = ub_h_s.slot[1].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_36 = ub_h_s.slot[2].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s2_u32 = ub_h_s.slot[2].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> view_37 = ub_h_s.slot[3].as<uint32_t>();
    const Tensor<uint32_t, Position::UB> ub_h_s3_u32 = ub_h_s.slot[3].as<uint32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_18 = ub_cv_g.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_38 = ub_cv_g.slot[0];
    const Tensor<int32_t, Position::UB> view_39 = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_ep_ub = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_ep_chunks = ub_cv_g.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_19 = ub_cv_u.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_40 = ub_cv_u.slot[0];
    const Tensor<float, Position::UB> view_41 = ub_cv_u.slot[0].as<float>();
    const Tensor<float, Position::UB> prob_ep_ub = ub_cv_u.slot[0].as<float>();
    const Tensor<float, Position::UB> prob_ep_chunks = ub_cv_u.slot[0].as<float>();
    const Tensor<bfloat16_t, Position::UB> slot_20 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_42 = ub_work.slot[0];
    const Tensor<int32_t, Position::UB> view_43 = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_on_ub = ub_work.slot[0].as<int32_t>();
    const Tensor<int32_t, Position::UB> r2s_on_chunks = ub_work.slot[0].as<int32_t>();
    const Tensor<bfloat16_t, Position::UB> slot_21 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_44 = ub_work.slot[0][1536];
    const Tensor<float, Position::UB> view_45 = ub_work.slot[0].as<float>()[768];
    const Tensor<float, Position::UB> prob_on_ub = ub_work.slot[0].as<float>()[768];
    const Tensor<float, Position::UB> prob_on_chunks = ub_work.slot[0].as<float>()[768];
    const Tensor<bfloat16_t, Position::UB> slot_22 = ub_work.slot[0];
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
    const int32_t mul_1 = G2_tile_m * 512;
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0)));
    const int32_t mul_2 = G2_tile_m * 16;
    const int32_t add_857 = mul_1 + mul_2;
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1)));
    const int32_t mul_3 = G2_hrows * 256;
    const int32_t add_858 = add_857 + mul_3;
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_857)));
    const int32_t mul_4 = G2_hrows * 8;
    const int32_t add_859 = add_858 + mul_4;
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_858)));
    const int32_t mul_5 = H * Eh_pad;
    const int32_t mul_299 = mul_5 * 4;
    const int32_t add_860 = add_859 + mul_299;
    const GMTensor<int32_t> tile_base_ws((__gm__ int32_t *)(workspace + (add_859)));
    const int32_t mul_6 = VH * Eh_pad;
    const int32_t mul_300 = mul_6 * 4;
    const int32_t add_861 = add_860 + mul_300;
    const GMTensor<int32_t> local_hist((__gm__ int32_t *)(workspace + (add_860)));
    const int32_t add_862 = add_861 + mul_300;
    const GMTensor<int32_t> core_base((__gm__ int32_t *)(workspace + (add_861)));
    const int32_t add_863 = add_862 + mul_299;
    const GMTensor<int32_t> expert_counts((__gm__ int32_t *)(workspace + (add_862)));
    const GMTensor<int32_t> expert_offsets((__gm__ int32_t *)(workspace + (add_863)));
    const GMTensor<int32_t> head0_done_ws((__gm__ int32_t *)(workspace + (add_863 + mul_299)));
    // sync.mutex vc id=0: the producer side; its 2 tokens are drained before the return
    VEC_READY<PIPE_V>(1);
    VEC_READY<PIPE_V>(1);
    // sync.mutex vc id=2: the producer side; its 4 tokens are drained before the return
    const int32_t idiv_100 = M0 / 128;
    const int32_t idiv_101 = M0 % 128;
    const bool idiv_102 = idiv_101 != 0;
    const bool idiv_103 = M0 < 0;
    const bool idiv_105 = idiv_103 == false;
    const bool idiv_106 = idiv_102 && idiv_105;
    const int32_t idiv_107 = (idiv_106) ? (1) : (0);
    const int32_t t0_sh = idiv_100 + idiv_107;
    const int32_t idiv_108 = M1 / 128;
    const int32_t idiv_109 = M1 % 128;
    const bool idiv_110 = idiv_109 != 0;
    const bool idiv_111 = M1 < 0;
    const bool idiv_113 = idiv_111 == false;
    const bool idiv_114 = idiv_110 && idiv_113;
    const int32_t idiv_115 = (idiv_114) ? (1) : (0);
    const int32_t t1_sh = idiv_108 + idiv_115;
    const int32_t idiv_116 = M2 / 128;
    const int32_t idiv_117 = M2 % 128;
    const bool idiv_118 = idiv_117 != 0;
    const bool idiv_119 = M2 < 0;
    const bool idiv_121 = idiv_119 == false;
    const bool idiv_122 = idiv_118 && idiv_121;
    const int32_t idiv_123 = (idiv_122) ? (1) : (0);
    const int32_t t2_sh = idiv_116 + idiv_123;
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_124 = rem_sh_tiles / G;
    const int32_t idiv_125 = rem_sh_tiles % G;
    const bool idiv_126 = idiv_125 != 0;
    const bool idiv_127 = rem_sh_tiles < 0;
    const bool idiv_128 = G < 0;
    const bool idiv_129 = idiv_127 == idiv_128;
    const bool idiv_130 = idiv_126 && idiv_129;
    const int32_t idiv_131 = (idiv_130) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_124 + idiv_131;
    const int32_t odd_sh = my_sh_tiles & 1;
    const int32_t idiv_132 = my_sh_tiles / 2;
    const int32_t idiv_133 = my_sh_tiles % 2;
    const bool idiv_134 = idiv_133 != 0;
    const bool idiv_135 = my_sh_tiles < 0;
    const bool idiv_137 = idiv_135 == false;
    const bool idiv_138 = idiv_134 && idiv_137;
    const int32_t idiv_139 = (idiv_138) ? (1) : (0);
    const int32_t n_sh_waves = idiv_132 + idiv_139;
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
    const int32_t idiv_140 = R / V;
    const int32_t idiv_141 = R % V;
    const bool idiv_142 = idiv_141 != 0;
    const bool idiv_144 = V < 0;
    const bool idiv_145 = false == idiv_144;
    const bool idiv_146 = idiv_142 && idiv_145;
    const int32_t idiv_147 = (idiv_146) ? (1) : (0);
    const int32_t xf_r_per = idiv_140 + idiv_147;
    const int32_t xf_r_lo = Min(vid * xf_r_per, R);
    const int32_t xf_r_hi = Min((vid + 1) * xf_r_per, R);
    const int32_t max_ = Max(0, xf_r_hi - xf_r_lo);
    const int32_t idiv_148 = max_ / 24;
    const int32_t idiv_149 = max_ % 24;
    const bool idiv_150 = idiv_149 != 0;
    const bool idiv_151 = max_ < 0;
    const bool idiv_153 = idiv_151 == false;
    const bool idiv_154 = idiv_150 && idiv_153;
    const int32_t idiv_155 = (idiv_154) ? (1) : (0);
    const int32_t n_xf_b = idiv_148 + idiv_155;
    const int32_t idiv_156 = S / 16;
    const int32_t idiv_157 = S % 16;
    const bool idiv_158 = idiv_157 != 0;
    const bool idiv_162 = idiv_158 && true;
    const int32_t idiv_163 = (idiv_162) ? (1) : (0);
    const int32_t s_blocks = idiv_156 + idiv_163;
    const int32_t idiv_164 = s_blocks / V;
    const int32_t idiv_165 = s_blocks % V;
    const bool idiv_166 = idiv_165 != 0;
    const bool idiv_169 = false != idiv_144;
    const bool idiv_170 = idiv_166 && idiv_169;
    const int32_t idiv_171 = (idiv_170) ? (1) : (0);
    const int32_t q_blk = idiv_164 - idiv_171;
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
            const int32_t idiv_172 = local_q_rows / 2;
            const int32_t idiv_173 = local_q_rows % 2;
            const bool idiv_174 = idiv_173 != 0;
            const bool idiv_175 = local_q_rows < 0;
            const bool idiv_177 = idiv_175 == false;
            const bool idiv_178 = idiv_174 && idiv_177;
            const int32_t idiv_179 = (idiv_178) ? (1) : (0);
            const int32_t n_sh_q_b = idiv_172 + idiv_179;
            const bool cmp_64 = n_sh_q_b > 0;
            int32_t gu_slot_v_4_state = 0;
            int32_t h_slot_v_4_state = 0;
            if (cmp_64) {
                const int32_t rn_p0 = Min(2, local_q_rows);
                ev_gu_valid.wait();
                const Tensor<bfloat16_t, Position::UB> slot_130 = ub_work.get(gu_slot_v_carry);
                const Tensor<bfloat16_t, Position::UB> view_217 = ub_work.get(gu_slot_v_carry);
                const GMTensor<bfloat16_t> view_218 = x_shared[(sh_r_lo * 6144)];
                gm_to_ub_pad(view_217, view_218, 1, (rn_p0 * 6144) * 2, 0, 0, false, 0, 4);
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
                    const Tensor<bfloat16_t, Position::UB> slot_131 = ub_work.get(add_118);
                    const Tensor<bfloat16_t, Position::UB> view_219 = ub_work.get(add_118);
                    const GMTensor<bfloat16_t> view_220 = x_shared[(r_nxt * 6144)];
                    gm_to_ub_pad(view_219, view_220, 1, (rn_nxt * 6144) * 2, 0, 0, false, 0, 4);
                    ev_gu_ready.set();
                    const int32_t r0 = sh_r_lo + (qb * 2);
                    const int32_t rn = Min(2, sh_r_hi - r0);
                    ev_gu_ready.wait();
                    ev_h_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_132 = ub_work.get(gu_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> slot_133 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_221 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint16_t, Position::UB> view_222 = ub_h_q.get(h_slot_v_carry_1).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> view_223 = ub_h_q.get(h_slot_v_carry_1).as<uint16_t>();
                    const Tensor<uint8_t, Position::UB> slot_134 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_224 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_225 = ub_h_sp.get(h_slot_v_carry_1);
                    ascrip::vf_mx_quant_bf16_to_mxfp8_256(
                        slot_132.ptr(), view_223.ptr(), view_225.ptr(), (int32_t)(rn * 24));
                    ev_gu_valid.set();
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const GMTensor<uint8_t> view_226 = x_shared_e4m3[(r0 * 6144)];
                    const Tensor<uint8_t, Position::UB> slot_135 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_227 = ub_h_q.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_228 = ub_h_q.get(h_slot_v_carry_1);
                    ub_to_gm_pad(view_226, view_228, 1, rn * 6144, 0, 0);
                    const GMTensor<uint8_t> view_229 = x_shared_scale[(r0 * 192)];
                    const Tensor<uint8_t, Position::UB> slot_136 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_230 = ub_h_sp.get(h_slot_v_carry_1);
                    const Tensor<uint8_t, Position::UB> view_231 = ub_h_sp.get(h_slot_v_carry_1);
                    ub_to_gm_pad(view_229, view_231, 1, rn * 192, 0, 0);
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
                const Tensor<bfloat16_t, Position::UB> slot_137 = ub_work.get(gu_slot_v_2);
                const Tensor<uint8_t, Position::UB> slot_138 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_232 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint16_t, Position::UB> view_233 = ub_h_q.get(h_slot_v_2).as<uint16_t>();
                const Tensor<uint16_t, Position::UB> view_234 = ub_h_q.get(h_slot_v_2).as<uint16_t>();
                const Tensor<uint8_t, Position::UB> slot_139 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_235 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_236 = ub_h_sp.get(h_slot_v_2);
                ascrip::vf_mx_quant_bf16_to_mxfp8_256(
                    slot_137.ptr(), view_234.ptr(), view_236.ptr(), (int32_t)(rn_lst * 24));
                ev_gu_valid.set();
                ev_h_ready.set();
                const int32_t gu_slot_v_3 = gu_slot_v_2 + 1;
                ev_h_ready.wait();
                const GMTensor<uint8_t> view_237 = x_shared_e4m3[(r_lst * 6144)];
                const Tensor<uint8_t, Position::UB> slot_140 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_238 = ub_h_q.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_239 = ub_h_q.get(h_slot_v_2);
                ub_to_gm_pad(view_237, view_239, 1, rn_lst * 6144, 0, 0);
                const GMTensor<uint8_t> view_240 = x_shared_scale[(r_lst * 192)];
                const Tensor<uint8_t, Position::UB> slot_141 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_241 = ub_h_sp.get(h_slot_v_2);
                const Tensor<uint8_t, Position::UB> view_242 = ub_h_sp.get(h_slot_v_2);
                ub_to_gm_pad(view_240, view_242, 1, rn_lst * 192, 0, 0);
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
        const int32_t mul_57 = gid * M_max;
        const int32_t h_base0_w0_1 = (mul_57 + m0_w0_1) * n_sh_h_chunks;
        const int32_t h_base1_w0_1 = (mul_57 + m1_w0_1) * n_sh_h_chunks;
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
                const int32_t idiv_180 = local_a1_1 / 2;
                const int32_t idiv_181 = local_a1_1 % 2;
                const bool idiv_182 = idiv_181 != 0;
                const bool idiv_183 = local_a1_1 < 0;
                const bool idiv_185 = idiv_183 == false;
                const bool idiv_186 = idiv_182 && idiv_185;
                const int32_t idiv_187 = (idiv_186) ? (1) : (0);
                const int32_t nb_a1_1 = idiv_180 + idiv_187;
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
                const int32_t idiv_188 = local_b1_1 / 2;
                const int32_t idiv_189 = local_b1_1 % 2;
                const bool idiv_190 = idiv_189 != 0;
                const bool idiv_191 = local_b1_1 < 0;
                const bool idiv_193 = idiv_191 == false;
                const bool idiv_194 = idiv_190 && idiv_193;
                const int32_t idiv_195 = (idiv_194) ? (1) : (0);
                const int32_t nb_b1_1 = idiv_188 + idiv_195;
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
    const int32_t idiv_196 = n_route_elems / 4;
    const int32_t idiv_197 = n_route_elems % 4;
    const bool idiv_198 = idiv_197 != 0;
    const bool idiv_199 = n_route_elems < 0;
    const bool idiv_201 = idiv_199 == false;
    const bool idiv_202 = idiv_198 && idiv_201;
    const int32_t idiv_203 = (idiv_202) ? (1) : (0);
    const int32_t hist_sz = idiv_196 + idiv_203;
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
                                const Tensor<bfloat16_t, Position::UB> slot_142 = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_143 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<float, Position::UB> view_243 = ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<uint16_t, Position::UB> view_244 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_142.ptr(), slot_142.ptr(),
                                    sh_gu_f32.ptr(), sh_gu_f32.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16.ptr(),
                                    ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_valid.wait();
                            const bool cmp_92 = local_vm1_w0_2 > 0;
                            if (cmp_92) {
                                const Tensor<bfloat16_t, Position::UB> slot_144 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_145 = ub_h_q.get((h_slot_v_carry_3 + 1));
                                const Tensor<float, Position::UB> view_245 = ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32_1 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<uint16_t, Position::UB> view_246 =
                                    ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_1 =
                                    ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_144.ptr(), slot_144.ptr(),
                                    sh_gu_f32_1.ptr(), sh_gu_f32_1.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                    out_q_u16_1.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm1_w0_2));
                            }
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b = gu_beat_v_carry_1 + 1;
                            WAIT_CUBE<PIPE_S>(1);
                            if (cmp_91) {
                                const Tensor<bfloat16_t, Position::UB> slot_146 = ub_cv_g.get(gu_b);
                                const Tensor<uint8_t, Position::UB> slot_147 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_148 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<float, Position::UB> view_247 = ub_cv_g.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32_2 = ub_cv_g.get(gu_b).as<float>();
                                const Tensor<uint16_t, Position::UB> view_248 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_2 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_146.ptr(), slot_146.ptr(),
                                    sh_gu_f32_2.ptr(), sh_gu_f32_2.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                    out_q_u16_2.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2));
                                const Tensor<uint8_t, Position::UB> view_249 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint32_t, Position::UB> view_250 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_251 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_251.ptr(), (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_ready.set();
                            if (cmp_92) {
                                const Tensor<bfloat16_t, Position::UB> slot_149 = ub_cv_u.get(gu_b);
                                const int32_t add_150 = h_slot_v_carry_3 + 1;
                                const Tensor<uint8_t, Position::UB> slot_150 = ub_h_q.get(add_150);
                                const Tensor<uint8_t, Position::UB> slot_151 = ub_h_sp.get(add_150);
                                const Tensor<float, Position::UB> view_252 = ub_cv_u.get(gu_b).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32_3 = ub_cv_u.get(gu_b).as<float>();
                                const Tensor<uint16_t, Position::UB> view_253 = ub_h_q.get(add_150).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_3 = ub_h_q.get(add_150).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_149.ptr(), slot_149.ptr(),
                                    sh_gu_f32_3.ptr(), sh_gu_f32_3.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                    out_q_u16_3.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1_w0_2));
                                const Tensor<uint8_t, Position::UB> view_254 = ub_h_sp.get(add_150);
                                const Tensor<uint32_t, Position::UB> view_255 = ub_h_sp.get(add_150).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_256 = ub_h_sp.get(add_150).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_256.ptr(), (int32_t)(local_vm1_w0_2));
                            }
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b_1 = gu_b + 1;
                            ev_h_ready.wait();
                            if (cmp_91) {
                                const Tensor<uint8_t, Position::UB> slot_152 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_153 = ub_h_sp.get(h_slot_v_carry_3);
                                const int32_t add_152 = h_base0_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_257 = sh_h_ws[((add_152 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_258 = ub_h_q.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_257, view_258, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_259 = sh_scale_ws[((add_152 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_260 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_261 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_262 = ub_h_sp.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_259, view_262, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                            }
                            ev_h_valid.set();
                            ev_h_ready.wait();
                            if (cmp_92) {
                                const int32_t add_155 = h_slot_v_carry_3 + 1;
                                const Tensor<uint8_t, Position::UB> slot_154 = ub_h_q.get(add_155);
                                const Tensor<uint8_t, Position::UB> slot_155 = ub_h_sp.get(add_155);
                                const int32_t add_157 = h_base1_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_263 = sh_h_ws[((add_157 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_264 = ub_h_q.get(add_155);
                                ub_to_gm_pad(view_263, view_264, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_265 = sh_scale_ws[((add_157 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_266 = ub_h_sp.get(add_155);
                                const Tensor<uint8_t, Position::UB> view_267 = ub_h_sp.get(add_155);
                                const Tensor<uint8_t, Position::UB> view_268 = ub_h_sp.get(add_155);
                                ub_to_gm_pad(view_265, view_268, 1, local_vm1_w0_2 * 8, 0, 0, 4);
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
                                const Tensor<bfloat16_t, Position::UB> slot_156 = ub_cv_g.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_157 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<float, Position::UB> view_269 = ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32_4 =
                                    ub_cv_g.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<uint16_t, Position::UB> view_270 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_4 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_156.ptr(), slot_156.ptr(),
                                    sh_gu_f32_4.ptr(), sh_gu_f32_4.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                    out_q_u16_4.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2));
                                const Tensor<bfloat16_t, Position::UB> slot_158 = ub_cv_u.get(gu_beat_v_carry_1);
                                const Tensor<uint8_t, Position::UB> slot_159 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_160 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<float, Position::UB> view_271 = ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<float, Position::UB> sh_gu_f32_5 =
                                    ub_cv_u.get(gu_beat_v_carry_1).as<float>();
                                const Tensor<uint16_t, Position::UB> view_272 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                const Tensor<uint16_t, Position::UB> out_q_u16_5 =
                                    ub_h_q.get(h_slot_v_carry_3).as<uint16_t>();
                                ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_158.ptr(), slot_158.ptr(),
                                    sh_gu_f32_5.ptr(), sh_gu_f32_5.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                    out_q_u16_5.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2));
                                const Tensor<uint8_t, Position::UB> view_273 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint32_t, Position::UB> view_274 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                const Tensor<uint32_t, Position::UB> view_275 =
                                    ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>();
                                ascrip::vf_mx_zip_s4_to_s8(
                                    ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_275.ptr(), (int32_t)(local_vm0_w0_2));
                            }
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gu_b_2 = gu_beat_v_carry_1 + 1;
                            ev_h_ready.wait();
                            if (cmp_97) {
                                const Tensor<uint8_t, Position::UB> slot_161 = ub_h_q.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> slot_162 = ub_h_sp.get(h_slot_v_carry_3);
                                const int32_t add_160 = h_base0_w0_2 + p0_done_carry_1;
                                const GMTensor<uint8_t> view_276 = sh_h_ws[((add_160 * 32768) + (sb_sh_row * 256))];
                                const Tensor<uint8_t, Position::UB> view_277 = ub_h_q.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_276, view_277, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                                const GMTensor<uint8_t> view_278 = sh_scale_ws[((add_160 * 1024) + (sb_sh_row * 8))];
                                const Tensor<uint8_t, Position::UB> view_279 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_280 = ub_h_sp.get(h_slot_v_carry_3);
                                const Tensor<uint8_t, Position::UB> view_281 = ub_h_sp.get(h_slot_v_carry_3);
                                ub_to_gm_pad(view_278, view_281, 1, local_vm0_w0_2 * 8, 0, 0, 4);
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
    int32_t q_w1_done_6_state = 0;
    int32_t w1_sent_7_state = 0;
    if (cmp_99) {
        const bool cmp_100 = odd_sh != 0;
        int32_t gu_beat_v_8_state = 0;
        int32_t h_slot_v_16_state = 0;
        int32_t p0_done_10_state = 0;
        int32_t q_w1_done_5_state = 0;
        int32_t w1_sent_6_state = 0;
        if (cmp_100) {
            int32_t gu_beat_v_7_state = gu_beat_v_5;
            int32_t h_slot_v_15_state = h_slot_v_13;
            int32_t p0_done_9_state = p0_done_6;
            int32_t q_w1_done_4_state = 0;
            int32_t w1_sent_5_state = 0;
            for (int32_t _pre = 0; _pre < 4; _pre += 1) {
                const int32_t gu_beat_v_carry_2 = (int32_t)(gu_beat_v_7_state);
                const int32_t h_slot_v_carry_4 = (int32_t)(h_slot_v_15_state);
                const int32_t p0_done_carry_2 = (int32_t)(p0_done_9_state);
                const int32_t q_w1_done_carry = (int32_t)(q_w1_done_4_state);
                const int32_t w1_sent_carry = (int32_t)(w1_sent_5_state);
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
                            const Tensor<bfloat16_t, Position::UB> slot_163 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_164 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<float, Position::UB> view_282 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_6 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<uint16_t, Position::UB> view_283 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_6 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_163.ptr(), slot_163.ptr(), sh_gu_f32_6.ptr(),
                                sh_gu_f32_6.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_6.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_valid.wait();
                        const bool cmp_104 = local_vm1_w0_2 > 0;
                        if (cmp_104) {
                            const Tensor<bfloat16_t, Position::UB> slot_165 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_166 = ub_h_q.get((h_slot_v_carry_4 + 1));
                            const Tensor<float, Position::UB> view_284 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_7 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<uint16_t, Position::UB> view_285 =
                                ub_h_q.get((h_slot_v_carry_4 + 1)).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_7 =
                                ub_h_q.get((h_slot_v_carry_4 + 1)).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_165.ptr(), slot_165.ptr(), sh_gu_f32_7.ptr(),
                                sh_gu_f32_7.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_7.ptr(), ub_h_s2.ptr(),
                                (int32_t)(local_vm1_w0_2));
                        }
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_4 = gu_beat_v_carry_2 + 1;
                        WAIT_CUBE<PIPE_S>(1);
                        if (cmp_103) {
                            const Tensor<bfloat16_t, Position::UB> slot_167 = ub_cv_g.get(gu_b_4);
                            const Tensor<uint8_t, Position::UB> slot_168 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_169 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<float, Position::UB> view_286 = ub_cv_g.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_8 = ub_cv_g.get(gu_b_4).as<float>();
                            const Tensor<uint16_t, Position::UB> view_287 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_8 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_167.ptr(), slot_167.ptr(),
                                sh_gu_f32_8.ptr(), sh_gu_f32_8.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_8.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2));
                            const Tensor<uint8_t, Position::UB> view_288 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint32_t, Position::UB> view_289 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_290 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_290.ptr(), (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_ready.set();
                        if (cmp_104) {
                            const Tensor<bfloat16_t, Position::UB> slot_170 = ub_cv_u.get(gu_b_4);
                            const int32_t add_164 = h_slot_v_carry_4 + 1;
                            const Tensor<uint8_t, Position::UB> slot_171 = ub_h_q.get(add_164);
                            const Tensor<uint8_t, Position::UB> slot_172 = ub_h_sp.get(add_164);
                            const Tensor<float, Position::UB> view_291 = ub_cv_u.get(gu_b_4).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_9 = ub_cv_u.get(gu_b_4).as<float>();
                            const Tensor<uint16_t, Position::UB> view_292 = ub_h_q.get(add_164).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_9 = ub_h_q.get(add_164).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_170.ptr(), slot_170.ptr(),
                                sh_gu_f32_9.ptr(), sh_gu_f32_9.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_9.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1_w0_2));
                            const Tensor<uint8_t, Position::UB> view_293 = ub_h_sp.get(add_164);
                            const Tensor<uint32_t, Position::UB> view_294 = ub_h_sp.get(add_164).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_295 = ub_h_sp.get(add_164).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_295.ptr(), (int32_t)(local_vm1_w0_2));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_5 = gu_b_4 + 1;
                        ev_h_ready.wait();
                        if (cmp_103) {
                            const Tensor<uint8_t, Position::UB> slot_173 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_174 = ub_h_sp.get(h_slot_v_carry_4);
                            const int32_t add_166 = h_base0_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_296 = sh_h_ws[((add_166 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_297 = ub_h_q.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_296, view_297, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_298 = sh_scale_ws[((add_166 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_299 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_300 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_301 = ub_h_sp.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_298, view_301, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        ev_h_ready.wait();
                        if (cmp_104) {
                            const int32_t add_169 = h_slot_v_carry_4 + 1;
                            const Tensor<uint8_t, Position::UB> slot_175 = ub_h_q.get(add_169);
                            const Tensor<uint8_t, Position::UB> slot_176 = ub_h_sp.get(add_169);
                            const int32_t add_171 = h_base1_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_302 = sh_h_ws[((add_171 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_303 = ub_h_q.get(add_169);
                            ub_to_gm_pad(view_302, view_303, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_304 = sh_scale_ws[((add_171 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_305 = ub_h_sp.get(add_169);
                            const Tensor<uint8_t, Position::UB> view_306 = ub_h_sp.get(add_169);
                            const Tensor<uint8_t, Position::UB> view_307 = ub_h_sp.get(add_169);
                            ub_to_gm_pad(view_304, view_307, 1, local_vm1_w0_2 * 8, 0, 0, 4);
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
                            const Tensor<bfloat16_t, Position::UB> slot_177 = ub_cv_g.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_178 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<float, Position::UB> view_308 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_10 = ub_cv_g.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<uint16_t, Position::UB> view_309 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_10 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_177.ptr(), slot_177.ptr(), sh_gu_f32_10.ptr(),
                                sh_gu_f32_10.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_10.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm0_w0_2));
                            const Tensor<bfloat16_t, Position::UB> slot_179 = ub_cv_u.get(gu_beat_v_carry_2);
                            const Tensor<uint8_t, Position::UB> slot_180 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_181 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<float, Position::UB> view_310 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_11 = ub_cv_u.get(gu_beat_v_carry_2).as<float>();
                            const Tensor<uint16_t, Position::UB> view_311 = ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_11 =
                                ub_h_q.get(h_slot_v_carry_4).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_179.ptr(), slot_179.ptr(),
                                sh_gu_f32_11.ptr(), sh_gu_f32_11.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_11.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2));
                            const Tensor<uint8_t, Position::UB> view_312 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint32_t, Position::UB> view_313 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_314 =
                                ub_h_sp.get(h_slot_v_carry_4).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_314.ptr(), (int32_t)(local_vm0_w0_2));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_b_6 = gu_beat_v_carry_2 + 1;
                        ev_h_ready.wait();
                        if (cmp_109) {
                            const Tensor<uint8_t, Position::UB> slot_182 = ub_h_q.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> slot_183 = ub_h_sp.get(h_slot_v_carry_4);
                            const int32_t add_174 = h_base0_w0_2 + p0_done_carry_2;
                            const GMTensor<uint8_t> view_315 = sh_h_ws[((add_174 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_316 = ub_h_q.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_315, view_316, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_317 = sh_scale_ws[((add_174 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_318 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_319 = ub_h_sp.get(h_slot_v_carry_4);
                            const Tensor<uint8_t, Position::UB> view_320 = ub_h_sp.get(h_slot_v_carry_4);
                            ub_to_gm_pad(view_317, view_320, 1, local_vm0_w0_2 * 8, 0, 0, 4);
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
                int32_t q_w1_done_3_state = 0;
                int32_t w1_sent_4_state = 0;
                if (cmp_111) {
                    const bool cmp_112 = q_w1_done_carry < nb_tot1_4;
                    int32_t q_w1_done_2_state = 0;
                    if (cmp_112) {
                        int32_t q_w1_done_1_state = 0;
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
                                const Tensor<bfloat16_t, Position::UB> slot_184 = ub_work.slot[1];
                                const Tensor<bfloat16_t, Position::UB> view_321 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_322 = x_shared[(r_cur_3 * 6144)];
                                const int32_t mul_78 = rn_4 * 6144;
                                gm_to_ub_pad(view_321, view_322, 1, mul_78 * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_185 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                    slot_185.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_4 * 24));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_323 = x_shared_e4m3[(r_cur_3 * 6144)];
                                ub_to_gm_pad(view_323, shq_out_u8, 1, mul_78, 0, 0);
                                const GMTensor<uint8_t> view_324 = x_shared_scale[(r_cur_3 * 192)];
                                ub_to_gm_pad(view_324, shq_sc_2x192, 1, rn_4 * 192, 0, 0);
                                ev_hs_valid.set();
                            }
                            q_w1_done_1_state = q_w1_done_carry + n_step;
                        } else {
                            q_w1_done_1_state = q_w1_done_carry;
                        }
                        q_w1_done_2_state = (int32_t)(q_w1_done_1_state);
                    } else {
                        q_w1_done_2_state = q_w1_done_carry;
                    }
                    const int32_t q_w1_done_2 = (int32_t)(q_w1_done_2_state);
                    const bool cmp_115 = w1_sent_carry == 0;
                    int32_t w1_sent_3_state = 0;
                    if (cmp_115) {
                        const bool cmp_116 = q_w1_done_2 >= nb_tot1_4;
                        int32_t w1_sent_2_state = 0;
                        if (cmp_116) {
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
                    q_w1_done_3_state = q_w1_done_2;
                    w1_sent_4_state = w1_sent_3;
                } else {
                    q_w1_done_3_state = q_w1_done_carry;
                    w1_sent_4_state = w1_sent_carry;
                }
                const int32_t q_w1_done_3 = (int32_t)(q_w1_done_3_state);
                const int32_t w1_sent_4 = (int32_t)(w1_sent_4_state);
                gu_beat_v_7_state = gu_beat_v_6;
                h_slot_v_15_state = h_slot_v_14;
                p0_done_9_state = p0_done_8;
                q_w1_done_4_state = q_w1_done_3;
                w1_sent_5_state = w1_sent_4;
            }
            const int32_t gu_beat_v_7 = (int32_t)(gu_beat_v_7_state);
            const int32_t h_slot_v_15 = (int32_t)(h_slot_v_15_state);
            const int32_t p0_done_9 = (int32_t)(p0_done_9_state);
            const int32_t q_w1_done_4 = (int32_t)(q_w1_done_4_state);
            const int32_t w1_sent_5 = (int32_t)(w1_sent_5_state);
            gu_beat_v_8_state = gu_beat_v_7;
            h_slot_v_16_state = h_slot_v_15;
            p0_done_10_state = p0_done_9;
            q_w1_done_5_state = q_w1_done_4;
            w1_sent_6_state = w1_sent_5;
        } else {
            gu_beat_v_8_state = gu_beat_v_5;
            h_slot_v_16_state = h_slot_v_13;
            p0_done_10_state = p0_done_6;
            q_w1_done_5_state = 0;
            w1_sent_6_state = 0;
        }
        const int32_t gu_beat_v_8 = (int32_t)(gu_beat_v_8_state);
        const int32_t h_slot_v_16 = (int32_t)(h_slot_v_16_state);
        const int32_t p0_done_10 = (int32_t)(p0_done_10_state);
        const int32_t q_w1_done_5 = (int32_t)(q_w1_done_5_state);
        const int32_t w1_sent_6 = (int32_t)(w1_sent_6_state);
        gu_beat_v_9_state = gu_beat_v_8;
        h_slot_v_17_state = h_slot_v_16;
        p0_done_11_state = p0_done_10;
        q_w1_done_6_state = q_w1_done_5;
        w1_sent_7_state = w1_sent_6;
    } else {
        gu_beat_v_9_state = gu_beat_v_5;
        h_slot_v_17_state = h_slot_v_13;
        p0_done_11_state = p0_done_6;
        q_w1_done_6_state = 0;
        w1_sent_7_state = 0;
    }
    const int32_t gu_beat_v_9 = (int32_t)(gu_beat_v_9_state);
    const int32_t h_slot_v_17 = (int32_t)(h_slot_v_17_state);
    const int32_t p0_done_11 = (int32_t)(p0_done_11_state);
    const int32_t q_w1_done_6 = (int32_t)(q_w1_done_6_state);
    const int32_t w1_sent_7 = (int32_t)(w1_sent_7_state);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    simt::launch<ascrip::simt_mx_route_scan1>(64, local_hist.ptr(), core_base.ptr(), expert_counts.ptr(),
        (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(VH));
    ALLVEC_READY<PIPE_V>(5);
    ALLVEC_WAIT<PIPE_S>(5);
    const bool cmp_117 = my_sh_tiles > 0;
    int32_t gu_beat_v_11_state = 0;
    int32_t h_slot_v_19_state = 0;
    int32_t p0_done_14_state = 0;
    if (cmp_117) {
        const bool cmp_118 = p0_done_11 < n_sh_h_chunks;
        int32_t gu_beat_v_10_state = 0;
        int32_t h_slot_v_18_state = 0;
        int32_t p0_done_13_state = 0;
        if (cmp_118) {
            const bool cmp_119 = can_pair_w0_6 != 0;
            int32_t gu_b_11_state = 0;
            int32_t h_s_8_state = 0;
            if (cmp_119) {
                WAIT_CUBE<PIPE_S>(1);
                ev_h_valid.wait();
                const bool cmp_120 = local_vm0_w0_2 > 0;
                if (cmp_120) {
                    const Tensor<bfloat16_t, Position::UB> slot_186 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_187 = ub_h_q.get(h_slot_v_17);
                    const Tensor<float, Position::UB> view_325 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_12 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<uint16_t, Position::UB> view_326 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_12 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_186.ptr(), slot_186.ptr(), sh_gu_f32_12.ptr(),
                        sh_gu_f32_12.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_12.ptr(), ub_h_s0.ptr(),
                        (int32_t)(local_vm0_w0_2));
                }
                ev_h_valid.wait();
                const bool cmp_121 = local_vm1_w0_2 > 0;
                if (cmp_121) {
                    const Tensor<bfloat16_t, Position::UB> slot_188 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_189 = ub_h_q.get((h_slot_v_17 + 1));
                    const Tensor<float, Position::UB> view_327 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_13 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<uint16_t, Position::UB> view_328 = ub_h_q.get((h_slot_v_17 + 1)).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_13 = ub_h_q.get((h_slot_v_17 + 1)).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_188.ptr(), slot_188.ptr(), sh_gu_f32_13.ptr(),
                        sh_gu_f32_13.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_13.ptr(), ub_h_s2.ptr(),
                        (int32_t)(local_vm1_w0_2));
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_8 = gu_beat_v_9 + 1;
                WAIT_CUBE<PIPE_S>(1);
                if (cmp_120) {
                    const Tensor<bfloat16_t, Position::UB> slot_190 = ub_cv_g.get(gu_b_8);
                    const Tensor<uint8_t, Position::UB> slot_191 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_192 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<float, Position::UB> view_329 = ub_cv_g.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_14 = ub_cv_g.get(gu_b_8).as<float>();
                    const Tensor<uint16_t, Position::UB> view_330 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_14 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_190.ptr(), slot_190.ptr(), sh_gu_f32_14.ptr(),
                        sh_gu_f32_14.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_14.ptr(), ub_h_s1.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<uint8_t, Position::UB> view_331 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint32_t, Position::UB> view_332 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_333 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_333.ptr(), (int32_t)(local_vm0_w0_2));
                }
                ev_h_ready.set();
                if (cmp_121) {
                    const Tensor<bfloat16_t, Position::UB> slot_193 = ub_cv_u.get(gu_b_8);
                    const int32_t add_181 = h_slot_v_17 + 1;
                    const Tensor<uint8_t, Position::UB> slot_194 = ub_h_q.get(add_181);
                    const Tensor<uint8_t, Position::UB> slot_195 = ub_h_sp.get(add_181);
                    const Tensor<float, Position::UB> view_334 = ub_cv_u.get(gu_b_8).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_15 = ub_cv_u.get(gu_b_8).as<float>();
                    const Tensor<uint16_t, Position::UB> view_335 = ub_h_q.get(add_181).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_15 = ub_h_q.get(add_181).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_193.ptr(), slot_193.ptr(), sh_gu_f32_15.ptr(),
                        sh_gu_f32_15.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_15.ptr(), ub_h_s3.ptr(),
                        (int32_t)(local_vm1_w0_2));
                    const Tensor<uint8_t, Position::UB> view_336 = ub_h_sp.get(add_181);
                    const Tensor<uint32_t, Position::UB> view_337 = ub_h_sp.get(add_181).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_338 = ub_h_sp.get(add_181).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_338.ptr(), (int32_t)(local_vm1_w0_2));
                }
                ev_h_ready.set();
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_9 = gu_b_8 + 1;
                ev_h_ready.wait();
                if (cmp_120) {
                    const Tensor<uint8_t, Position::UB> slot_196 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_197 = ub_h_sp.get(h_slot_v_17);
                    const int32_t add_183 = h_base0_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_339 = sh_h_ws[((add_183 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_340 = ub_h_q.get(h_slot_v_17);
                    ub_to_gm_pad(view_339, view_340, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_341 = sh_scale_ws[((add_183 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_342 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_343 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_344 = ub_h_sp.get(h_slot_v_17);
                    ub_to_gm_pad(view_341, view_344, 1, local_vm0_w0_2 * 8, 0, 0, 4);
                }
                ev_h_valid.set();
                ev_h_ready.wait();
                if (cmp_121) {
                    const int32_t add_186 = h_slot_v_17 + 1;
                    const Tensor<uint8_t, Position::UB> slot_198 = ub_h_q.get(add_186);
                    const Tensor<uint8_t, Position::UB> slot_199 = ub_h_sp.get(add_186);
                    const int32_t add_188 = h_base1_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_345 = sh_h_ws[((add_188 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_346 = ub_h_q.get(add_186);
                    ub_to_gm_pad(view_345, view_346, 1, local_vm1_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_347 = sh_scale_ws[((add_188 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_348 = ub_h_sp.get(add_186);
                    const Tensor<uint8_t, Position::UB> view_349 = ub_h_sp.get(add_186);
                    const Tensor<uint8_t, Position::UB> view_350 = ub_h_sp.get(add_186);
                    ub_to_gm_pad(view_347, view_350, 1, local_vm1_w0_2 * 8, 0, 0, 4);
                }
                ev_h_valid.set();
                const int32_t h_s_6 = h_slot_v_17 + 2;
                gu_b_11_state = gu_b_9;
                h_s_8_state = h_s_6;
            } else {
                WAIT_CUBE<PIPE_S>(1);
                ev_h_valid.wait();
                const bool cmp_126 = local_vm0_w0_2 > 0;
                if (cmp_126) {
                    const Tensor<bfloat16_t, Position::UB> slot_200 = ub_cv_g.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_201 = ub_h_q.get(h_slot_v_17);
                    const Tensor<float, Position::UB> view_351 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_16 = ub_cv_g.get(gu_beat_v_9).as<float>();
                    const Tensor<uint16_t, Position::UB> view_352 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_16 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_200.ptr(), slot_200.ptr(), sh_gu_f32_16.ptr(),
                        sh_gu_f32_16.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_16.ptr(), ub_h_s0.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<bfloat16_t, Position::UB> slot_202 = ub_cv_u.get(gu_beat_v_9);
                    const Tensor<uint8_t, Position::UB> slot_203 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_204 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<float, Position::UB> view_353 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<float, Position::UB> sh_gu_f32_17 = ub_cv_u.get(gu_beat_v_9).as<float>();
                    const Tensor<uint16_t, Position::UB> view_354 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    const Tensor<uint16_t, Position::UB> out_q_u16_17 = ub_h_q.get(h_slot_v_17).as<uint16_t>();
                    ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_202.ptr(), slot_202.ptr(), sh_gu_f32_17.ptr(),
                        sh_gu_f32_17.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_17.ptr(), ub_h_s1.ptr(),
                        (int32_t)(local_vm0_w0_2));
                    const Tensor<uint8_t, Position::UB> view_355 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint32_t, Position::UB> view_356 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    const Tensor<uint32_t, Position::UB> view_357 = ub_h_sp.get(h_slot_v_17).as<uint32_t>();
                    ascrip::vf_mx_zip_s4_to_s8(
                        ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_357.ptr(), (int32_t)(local_vm0_w0_2));
                }
                ev_h_ready.set();
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_10 = gu_beat_v_9 + 1;
                ev_h_ready.wait();
                if (cmp_126) {
                    const Tensor<uint8_t, Position::UB> slot_205 = ub_h_q.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> slot_206 = ub_h_sp.get(h_slot_v_17);
                    const int32_t add_191 = h_base0_w0_2 + p0_done_11;
                    const GMTensor<uint8_t> view_358 = sh_h_ws[((add_191 * 32768) + (sb_sh_row * 256))];
                    const Tensor<uint8_t, Position::UB> view_359 = ub_h_q.get(h_slot_v_17);
                    ub_to_gm_pad(view_358, view_359, 1, local_vm0_w0_2 * 256, 0, 0, 4);
                    const GMTensor<uint8_t> view_360 = sh_scale_ws[((add_191 * 1024) + (sb_sh_row * 8))];
                    const Tensor<uint8_t, Position::UB> view_361 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_362 = ub_h_sp.get(h_slot_v_17);
                    const Tensor<uint8_t, Position::UB> view_363 = ub_h_sp.get(h_slot_v_17);
                    ub_to_gm_pad(view_360, view_363, 1, local_vm0_w0_2 * 8, 0, 0, 4);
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
        const GMTensor<int32_t> view_364 = head0_done_ws;
        ub_to_gm_pad(view_364, meta_ub, 1, 64, 0, 0);
        ev_r_off_m32s.set();
        ev_r_off_m32s.wait();
        int32_t global_pos_4_state = 0;
        int32_t total_tiles_s_4_state = 0;
        for (int32_t h = 0; h < H; h += 1) {
            const int32_t global_pos_carry = (int32_t)(global_pos_4_state);
            const int32_t total_tiles_s_carry = (int32_t)(total_tiles_s_4_state);
            const Tensor<int32_t, Position::UB> view_365 = ub_work.slot[0].as<int32_t>();
            const GMTensor<int32_t> view_366 = expert_counts[(h * Eh_pad)];
            gm_to_ub_pad(view_365, view_366, 1, Eh_pad * 4, 0, 0);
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
                const bool cmp_129 = cnt_e > 0;
                int32_t global_pos_2_state = 0;
                int32_t total_tiles_s_2_state = 0;
                if (cmp_129) {
                    const int32_t idiv_204 = cnt_e / 16;
                    const int32_t idiv_205 = cnt_e % 16;
                    const bool idiv_206 = idiv_205 != 0;
                    const bool idiv_207 = cnt_e < 0;
                    const bool idiv_209 = idiv_207 == false;
                    const bool idiv_210 = idiv_206 && idiv_209;
                    const int32_t idiv_211 = (idiv_210) ? (1) : (0);
                    const int32_t idiv_212 = idiv_204 + idiv_211;
                    const int32_t align = idiv_212 * 16;
                    const int32_t global_pos_1 = global_pos_carry_1 + align;
                    const int32_t idiv_213 = cnt_e / 256;
                    const int32_t idiv_214 = cnt_e % 256;
                    const bool idiv_215 = idiv_214 != 0;
                    const bool idiv_219 = idiv_215 && idiv_209;
                    const int32_t idiv_220 = (idiv_219) ? (1) : (0);
                    const int32_t ceil_div = idiv_213 + idiv_220;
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
            const int32_t sub_177 = Eh_pad - E_per_h;
            for (int32_t e_p = 0; e_p < sub_177; e_p += 1) {
                const int32_t add_195 = E_per_h + e_p;
                const Tensor<int32_t, Position::UB> point_3 = ub_work.slot[0].as<int32_t>()[(256 + add_195)];
                point_3.store(0, (int32_t)(0));
                const Tensor<int32_t, Position::UB> point_4 = ub_work.slot[1].as<int32_t>()[add_195];
                point_4.store(0, (int32_t)(0));
            }
            ev_r_s2m3.set();
            ev_r_s2m3.wait();
            const GMTensor<int32_t> view_367 = expert_offsets[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_368 = ub_work.slot[0].as<int32_t>()[256];
            const int32_t mul_276 = Eh_pad * 4;
            ub_to_gm_pad(view_367, view_368, 1, mul_276, 0, 0);
            const GMTensor<int32_t> view_369 = tile_base_ws[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_370 = ub_work.slot[1].as<int32_t>();
            ub_to_gm_pad(view_369, view_370, 1, mul_276, 0, 0);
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
        const GMTensor<int32_t> view_371 = meta_out;
        ub_to_gm_pad(view_371, meta_ub, 1, 64, 0, 0);
        ev_r_m32v.set();
        ev_r_m32v.wait();
    }
    ALLVEC_READY<PIPE_MTE3>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    ev_idx_s2m2.set();
    ev_idx_s2m2.wait();
    const bool cmp_131 = my_sh_tiles > 0;
    int32_t h_slot_v_29_state = 0;
    int32_t scat_step_24_state = 0;
    int32_t xf_done_15_state = 0;
    if (cmp_131) {
        int32_t gu_beat_v_19_state = gu_beat_v_11;
        int32_t h_slot_v_26_state = h_slot_v_19;
        int32_t scat_step_23_state = 0;
        int32_t xf_done_14_state = 0;
        for (int32_t w_sh_1 = 0; w_sh_1 < n_sh_waves; w_sh_1 += 1) {
            const int32_t gu_beat_v_carry_3 = (int32_t)(gu_beat_v_19_state);
            const int32_t h_slot_v_carry_5 = (int32_t)(h_slot_v_26_state);
            const int32_t scat_step_carry = (int32_t)(scat_step_23_state);
            const int32_t xf_done_carry = (int32_t)(xf_done_14_state);
            const bool cmp_132 = odd_sh != 0;
            int32_t has_m1_15_state = 0;
            int32_t m0_idx_12_state = 0;
            int32_t m1_idx_9_state = 0;
            if (cmp_132) {
                const bool cmp_133 = w_sh_1 == 0;
                int32_t has_m1_13_state = 0;
                int32_t m0_idx_10_state = 0;
                int32_t m1_idx_7_state = 0;
                if (cmp_133) {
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
            const int32_t sub_183 = (G - 1) - gid;
            const int32_t sh_tid_8 = sub_183 + (m0_idx_12 * G);
            const bool cmp_134 = sh_tid_8 < t0_sh;
            int32_t mod_id_44_state = 0;
            int32_t vm_44_state = 0;
            if (cmp_134) {
                const int32_t row_start_40 = sh_tid_8 * 128;
                const int32_t vm_40 = Min(128, M0 - row_start_40);
                mod_id_44_state = 0;
                vm_44_state = vm_40;
            } else {
                const bool cmp_135 = sh_tid_8 < (t0_sh + t1_sh);
                int32_t mod_id_43_state = 0;
                int32_t vm_43_state = 0;
                if (cmp_135) {
                    const int32_t local_t_16 = sh_tid_8 - t0_sh;
                    const int32_t row_start_41 = M0 + (local_t_16 * 128);
                    const int32_t vm_41 = Min(128, (M0 + M1) - row_start_41);
                    mod_id_43_state = 1;
                    vm_43_state = vm_41;
                } else {
                    const int32_t local_t_17 = (sh_tid_8 - t0_sh) - t1_sh;
                    const int32_t add_202 = M0 + M1;
                    const int32_t row_start_42 = add_202 + (local_t_17 * 128);
                    const int32_t vm_42 = Min(128, (add_202 + M2) - row_start_42);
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
            const bool cmp_136 = has_m1_15 != 0;
            int32_t can_pair_11_state = 0;
            int32_t vm_sh1_3_state = 0;
            if (cmp_136) {
                const int32_t sh_tid_9 = sub_183 + (m1_idx_9 * G);
                const bool cmp_137 = sh_tid_9 < t0_sh;
                int32_t mod_id_49_state = 0;
                int32_t vm_49_state = 0;
                if (cmp_137) {
                    const int32_t row_start_45 = sh_tid_9 * 128;
                    const int32_t vm_45 = Min(128, M0 - row_start_45);
                    mod_id_49_state = 0;
                    vm_49_state = vm_45;
                } else {
                    const bool cmp_138 = sh_tid_9 < (t0_sh + t1_sh);
                    int32_t mod_id_48_state = 0;
                    int32_t vm_48_state = 0;
                    if (cmp_138) {
                        const int32_t local_t_18 = sh_tid_9 - t0_sh;
                        const int32_t row_start_46 = M0 + (local_t_18 * 128);
                        const int32_t vm_46 = Min(128, (M0 + M1) - row_start_46);
                        mod_id_48_state = 1;
                        vm_48_state = vm_46;
                    } else {
                        const int32_t local_t_19 = (sh_tid_9 - t0_sh) - t1_sh;
                        const int32_t add_207 = M0 + M1;
                        const int32_t row_start_47 = add_207 + (local_t_19 * 128);
                        const int32_t vm_47 = Min(128, (add_207 + M2) - row_start_47);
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
                const bool cmp_139 = has_mod == 0;
                int32_t can_pair_10_state = 0;
                if (cmp_139) {
                    can_pair_10_state = 1;
                } else {
                    const bool cmp_140 = mod_id_44 == mod_id_49;
                    int32_t can_pair_9_state = 0;
                    if (cmp_140) {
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
            const int32_t add_210 = w_sh_1 + 1;
            const bool cmp_141 = add_210 < n_sh_waves;
            int32_t has_next_w_2_state = 0;
            int32_t local_a_2_state = 0;
            int32_t local_b_3_state = 0;
            int32_t nb_a_2_state = 0;
            int32_t nb_tot_2_state = 0;
            int32_t r_lo_a_2_state = 0;
            int32_t r_lo_b_3_state = 0;
            if (cmp_141) {
                int32_t has_m1_20_state = 0;
                int32_t m0_idx_17_state = 0;
                int32_t m1_idx_13_state = 0;
                if (cmp_132) {
                    const bool cmp_143 = add_210 == 0;
                    int32_t has_m1_18_state = 0;
                    int32_t m0_idx_15_state = 0;
                    int32_t m1_idx_11_state = 0;
                    if (cmp_143) {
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
                    const int32_t m0_idx_16 = add_210 * 2;
                    const int32_t m1_idx_12 = m0_idx_16 + 1;
                    has_m1_20_state = 1;
                    m0_idx_17_state = m0_idx_16;
                    m1_idx_13_state = m1_idx_12;
                }
                const int32_t has_m1_20 = (int32_t)(has_m1_20_state);
                const int32_t m0_idx_17 = (int32_t)(m0_idx_17_state);
                const int32_t m1_idx_13 = (int32_t)(m1_idx_13_state);
                const int32_t sh_tid_10 = sub_183 + (m0_idx_17 * G);
                const bool cmp_144 = sh_tid_10 < t0_sh;
                int32_t row_start_54_state = 0;
                int32_t vm_54_state = 0;
                if (cmp_144) {
                    const int32_t row_start_50 = sh_tid_10 * 128;
                    const int32_t vm_50 = Min(128, M0 - row_start_50);
                    row_start_54_state = row_start_50;
                    vm_54_state = vm_50;
                } else {
                    const bool cmp_145 = sh_tid_10 < (t0_sh + t1_sh);
                    int32_t row_start_53_state = 0;
                    int32_t vm_53_state = 0;
                    if (cmp_145) {
                        const int32_t local_t_20 = sh_tid_10 - t0_sh;
                        const int32_t row_start_51 = M0 + (local_t_20 * 128);
                        const int32_t vm_51 = Min(128, (M0 + M1) - row_start_51);
                        row_start_53_state = row_start_51;
                        vm_53_state = vm_51;
                    } else {
                        const int32_t local_t_21 = (sh_tid_10 - t0_sh) - t1_sh;
                        const int32_t add_214 = M0 + M1;
                        const int32_t row_start_52 = add_214 + (local_t_21 * 128);
                        const int32_t vm_52 = Min(128, (add_214 + M2) - row_start_52);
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
                const int32_t idiv_221 = local_a_1 / 2;
                const int32_t idiv_222 = local_a_1 % 2;
                const bool idiv_223 = idiv_222 != 0;
                const bool idiv_224 = local_a_1 < 0;
                const bool idiv_226 = idiv_224 == false;
                const bool idiv_227 = idiv_223 && idiv_226;
                const int32_t idiv_228 = (idiv_227) ? (1) : (0);
                const int32_t nb_a_1 = idiv_221 + idiv_228;
                const bool cmp_146 = has_m1_20 != 0;
                int32_t local_b_2_state = 0;
                int32_t nb_b_2_state = 0;
                int32_t r_lo_b_2_state = 0;
                if (cmp_146) {
                    const int32_t sh_tid_11 = sub_183 + (m1_idx_13 * G);
                    const bool cmp_147 = sh_tid_11 < t0_sh;
                    int32_t row_start_59_state = 0;
                    int32_t vm_59_state = 0;
                    if (cmp_147) {
                        const int32_t row_start_55 = sh_tid_11 * 128;
                        const int32_t vm_55 = Min(128, M0 - row_start_55);
                        row_start_59_state = row_start_55;
                        vm_59_state = vm_55;
                    } else {
                        const bool cmp_148 = sh_tid_11 < (t0_sh + t1_sh);
                        int32_t row_start_58_state = 0;
                        int32_t vm_58_state = 0;
                        if (cmp_148) {
                            const int32_t local_t_22 = sh_tid_11 - t0_sh;
                            const int32_t row_start_56 = M0 + (local_t_22 * 128);
                            const int32_t vm_56 = Min(128, (M0 + M1) - row_start_56);
                            row_start_58_state = row_start_56;
                            vm_58_state = vm_56;
                        } else {
                            const int32_t local_t_23 = (sh_tid_11 - t0_sh) - t1_sh;
                            const int32_t add_219 = M0 + M1;
                            const int32_t row_start_57 = add_219 + (local_t_23 * 128);
                            const int32_t vm_57 = Min(128, (add_219 + M2) - row_start_57);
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
                    const int32_t idiv_229 = local_b_1 / 2;
                    const int32_t idiv_230 = local_b_1 % 2;
                    const bool idiv_231 = idiv_230 != 0;
                    const bool idiv_232 = local_b_1 < 0;
                    const bool idiv_234 = idiv_232 == false;
                    const bool idiv_235 = idiv_231 && idiv_234;
                    const int32_t idiv_236 = (idiv_235) ? (1) : (0);
                    const int32_t nb_b_1 = idiv_229 + idiv_236;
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
            const bool cmp_149 = w_sh_1 == 0;
            int32_t q_done_2_state = 0;
            int32_t wave_next_sent_1_state = 0;
            if (cmp_149) {
                q_done_2_state = q_w1_done_6;
                wave_next_sent_1_state = w1_sent_7;
            } else {
                q_done_2_state = 0;
                wave_next_sent_1_state = 0;
            }
            const int32_t q_done_2 = (int32_t)(q_done_2_state);
            const int32_t wave_next_sent_1 = (int32_t)(wave_next_sent_1_state);
            const bool cmp_150 = can_pair_11 != 0;
            int32_t gu_beat_v_18_state = 0;
            int32_t h_slot_v_25_state = 0;
            int32_t q_done_15_state = 0;
            int32_t scat_step_22_state = 0;
            int32_t wave_next_sent_17_state = 0;
            int32_t xf_done_13_state = 0;
            if (cmp_150) {
                const int32_t local_vm0 = Min(64, Max(vm_44 - sb_sh_row, 0));
                const int32_t local_vm1 = Min(64, Max(vm_sh1_3 - sb_sh_row, 0));
                const int32_t mul_100 = gid * M_max;
                const int32_t h_base0 = (mul_100 + m0_idx_12) * n_sh_h_chunks;
                const int32_t h_base1 = (mul_100 + m1_idx_9) * n_sh_h_chunks;
                int32_t p_start_1_state = 0;
                if (cmp_149) {
                    p_start_1_state = p0_done_14;
                } else {
                    p_start_1_state = 0;
                }
                const int32_t p_start_1 = (int32_t)(p_start_1_state);
                int32_t gu_beat_v_14_state = gu_beat_v_carry_3;
                int32_t h_slot_v_21_state = h_slot_v_carry_5;
                int32_t q_done_9_state = q_done_2;
                int32_t scat_step_13_state = scat_step_carry;
                int32_t wave_next_sent_10_state = wave_next_sent_1;
                int32_t xf_done_7_state = xf_done_carry;
                for (int32_t p_sh_1 = p_start_1; p_sh_1 < n_sh_h_chunks; p_sh_1 += 1) {
                    const int32_t gu_beat_v_carry_4 = (int32_t)(gu_beat_v_14_state);
                    const int32_t h_slot_v_carry_6 = (int32_t)(h_slot_v_21_state);
                    const int32_t q_done_carry = (int32_t)(q_done_9_state);
                    const int32_t scat_step_carry_1 = (int32_t)(scat_step_13_state);
                    const int32_t wave_next_sent_carry = (int32_t)(wave_next_sent_10_state);
                    const int32_t xf_done_carry_1 = (int32_t)(xf_done_7_state);
                    WAIT_CUBE<PIPE_S>(1);
                    ev_h_valid.wait();
                    if (local_vm0 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_207 = ub_cv_g.get(gu_beat_v_carry_4);
                        const Tensor<uint8_t, Position::UB> slot_208 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<float, Position::UB> view_372 = ub_cv_g.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> sh_gu_f32_18 = ub_cv_g.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<uint16_t, Position::UB> view_373 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_18 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_207.ptr(), slot_207.ptr(), sh_gu_f32_18.ptr(),
                            sh_gu_f32_18.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_18.ptr(), ub_h_s0.ptr(),
                            (int32_t)(local_vm0));
                    }
                    ev_h_valid.wait();
                    if (local_vm1 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_209 = ub_cv_u.get(gu_beat_v_carry_4);
                        const Tensor<uint8_t, Position::UB> slot_210 = ub_h_q.get((h_slot_v_carry_6 + 1));
                        const Tensor<float, Position::UB> view_374 = ub_cv_u.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<float, Position::UB> sh_gu_f32_19 = ub_cv_u.get(gu_beat_v_carry_4).as<float>();
                        const Tensor<uint16_t, Position::UB> view_375 =
                            ub_h_q.get((h_slot_v_carry_6 + 1)).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_19 =
                            ub_h_q.get((h_slot_v_carry_6 + 1)).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_209.ptr(), slot_209.ptr(), sh_gu_f32_19.ptr(),
                            sh_gu_f32_19.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_19.ptr(), ub_h_s2.ptr(),
                            (int32_t)(local_vm1));
                    }
                    VEC_READY<PIPE_V>(1);
                    const int32_t gu_beat_v_12 = gu_beat_v_carry_4 + 1;
                    const bool cmp_154 = q_done_carry < nb_tot_2;
                    int32_t q_done_5_state = 0;
                    int32_t scat_step_6_state = 0;
                    int32_t xf_done_3_state = 0;
                    if (cmp_154) {
                        int32_t q_done_4_state = 0;
                        if (cmp_154) {
                            const int32_t n_step_1 = Min(8, nb_tot_2 - q_done_carry);
                            for (int32_t bi_step_1 = 0; bi_step_1 < n_step_1; bi_step_1 += 1) {
                                const int32_t bi_1 = q_done_carry + bi_step_1;
                                const bool cmp_156 = bi_1 < nb_a_2;
                                int32_t r_cur_7_state = 0;
                                int32_t rn_8_state = 0;
                                if (cmp_156) {
                                    const int32_t r_off_2 = bi_1 * 2;
                                    const int32_t r_cur_5 = r_lo_a_2 + r_off_2;
                                    const int32_t rn_6 = Min(2, local_a_2 - r_off_2);
                                    r_cur_7_state = r_cur_5;
                                    rn_8_state = rn_6;
                                } else {
                                    const int32_t r_off_3 = (bi_1 - nb_a_2) * 2;
                                    const int32_t r_cur_6 = r_lo_b_3 + r_off_3;
                                    const int32_t rn_7 = Min(2, local_b_3 - r_off_3);
                                    r_cur_7_state = r_cur_6;
                                    rn_8_state = rn_7;
                                }
                                const int32_t r_cur_7 = (int32_t)(r_cur_7_state);
                                const int32_t rn_8 = (int32_t)(rn_8_state);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_211 = ub_work.slot[1];
                                const Tensor<bfloat16_t, Position::UB> view_376 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_377 = x_shared[(r_cur_7 * 6144)];
                                const int32_t mul_102 = rn_8 * 6144;
                                gm_to_ub_pad(view_376, view_377, 1, mul_102 * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_212 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                    slot_212.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_8 * 24));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_378 = x_shared_e4m3[(r_cur_7 * 6144)];
                                ub_to_gm_pad(view_378, shq_out_u8, 1, mul_102, 0, 0);
                                const GMTensor<uint8_t> view_379 = x_shared_scale[(r_cur_7 * 192)];
                                ub_to_gm_pad(view_379, shq_sc_2x192, 1, rn_8 * 192, 0, 0);
                                ev_hs_valid.set();
                            }
                            q_done_4_state = q_done_carry + n_step_1;
                        } else {
                            q_done_4_state = q_done_carry;
                        }
                        q_done_5_state = (int32_t)(q_done_4_state);
                        scat_step_6_state = scat_step_carry_1;
                        xf_done_3_state = xf_done_carry_1;
                    } else {
                        const bool cmp_157 = xf_done_carry_1 < n_xf_b;
                        int32_t scat_step_5_state = 0;
                        int32_t xf_done_2_state = 0;
                        if (cmp_157) {
                            const int32_t n_xstep = Min(16, n_xf_b - xf_done_carry_1);
                            for (int32_t xi_step = 0; xi_step < n_xstep; xi_step += 1) {
                                const int32_t xi = xf_done_carry_1 + xi_step;
                                const int32_t r0_1 = xf_r_lo + (xi * 24);
                                const int32_t rn_9 = Min(24, xf_r_hi - r0_1);
                                const int64_t r0_64 = (int64_t)(r0_1);
                                const int64_t rn_64 = (int64_t)(rn_9);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_213 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_380 = x_flat[(r0_64 * 512)];
                                gm_to_ub_pad(slot_213, view_380, 1, (rn_9 * 512) * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_214 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mx8_544(
                                    slot_214.ptr(), xf_mx8_u16.ptr(), xf_mx8_u8.ptr(), (int32_t)(rn_9));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_381 = x_flat_mx8[(r0_64 * 544)];
                                ub_to_gm_pad(view_381, xf_mx8_u8, 1, rn_9 * 544, 0, 0, 4);
                                ev_hs_valid.set();
                            }
                            const int32_t xf_done_1 = xf_done_carry_1 + n_xstep;
                            scat_step_5_state = scat_step_carry_1;
                            xf_done_2_state = xf_done_1;
                        } else {
                            const bool cmp_158 = scat_step_carry_1 == 0;
                            int32_t scat_step_4_state = 0;
                            if (cmp_158) {
                                simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                    expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                    (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                    (int32_t)(T_cap));
                                scat_step_4_state = 1;
                            } else {
                                const bool cmp_159 = scat_step_carry_1 <= (H * 16);
                                int32_t scat_step_3_state = 0;
                                if (cmp_159) {
                                    const int32_t idx_sc = scat_step_carry_1 - 1;
                                    const int32_t idiv_237 = idx_sc / 16;
                                    const int32_t idiv_238 = idx_sc % 16;
                                    const bool idiv_239 = idiv_238 != 0;
                                    const bool idiv_240 = idx_sc < 0;
                                    const bool idiv_242 = idiv_240 != false;
                                    const bool idiv_243 = idiv_239 && idiv_242;
                                    const int32_t idiv_244 = (idiv_243) ? (1) : (0);
                                    const int32_t h_sc = idiv_237 - idiv_244;
                                    const int32_t sl_sc = idx_sc & 15;
                                    const int32_t idiv_245 = n_route_elems / 16;
                                    const int32_t idiv_246 = n_route_elems % 16;
                                    const bool idiv_247 = idiv_246 != 0;
                                    const bool idiv_248 = n_route_elems < 0;
                                    const bool idiv_250 = idiv_248 == false;
                                    const bool idiv_251 = idiv_247 && idiv_250;
                                    const int32_t idiv_252 = (idiv_251) ? (1) : (0);
                                    const int32_t sc_sz = idiv_245 + idiv_252;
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
                                    scat_step_3_state = scat_step_carry_1 + 1;
                                } else {
                                    scat_step_3_state = scat_step_carry_1;
                                }
                                scat_step_4_state = (int32_t)(scat_step_3_state);
                            }
                            scat_step_5_state = (int32_t)(scat_step_4_state);
                            xf_done_2_state = xf_done_carry_1;
                        }
                        const int32_t scat_step_5 = (int32_t)(scat_step_5_state);
                        const int32_t xf_done_2 = (int32_t)(xf_done_2_state);
                        q_done_5_state = q_done_carry;
                        scat_step_6_state = scat_step_5;
                        xf_done_3_state = xf_done_2;
                    }
                    const int32_t q_done_5 = (int32_t)(q_done_5_state);
                    const int32_t scat_step_6 = (int32_t)(scat_step_6_state);
                    const int32_t xf_done_3 = (int32_t)(xf_done_3_state);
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
                        const Tensor<bfloat16_t, Position::UB> slot_215 = ub_cv_g.get(gu_beat_v_12);
                        const Tensor<uint8_t, Position::UB> slot_216 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> slot_217 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<float, Position::UB> view_382 = ub_cv_g.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> sh_gu_f32_20 = ub_cv_g.get(gu_beat_v_12).as<float>();
                        const Tensor<uint16_t, Position::UB> view_383 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_20 = ub_h_q.get(h_slot_v_carry_6).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_215.ptr(), slot_215.ptr(), sh_gu_f32_20.ptr(),
                            sh_gu_f32_20.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_20.ptr(), ub_h_s1.ptr(),
                            (int32_t)(local_vm0));
                        const Tensor<uint8_t, Position::UB> view_384 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint32_t, Position::UB> view_385 = ub_h_sp.get(h_slot_v_carry_6).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_386 = ub_h_sp.get(h_slot_v_carry_6).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(
                            ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_386.ptr(), (int32_t)(local_vm0));
                    }
                    ev_h_ready.set();
                    const bool cmp_167 = local_vm1 > 0;
                    if (cmp_167) {
                        const Tensor<bfloat16_t, Position::UB> slot_218 = ub_cv_u.get(gu_beat_v_12);
                        const int32_t add_231 = h_slot_v_carry_6 + 1;
                        const Tensor<uint8_t, Position::UB> slot_219 = ub_h_q.get(add_231);
                        const Tensor<uint8_t, Position::UB> slot_220 = ub_h_sp.get(add_231);
                        const Tensor<float, Position::UB> view_387 = ub_cv_u.get(gu_beat_v_12).as<float>();
                        const Tensor<float, Position::UB> sh_gu_f32_21 = ub_cv_u.get(gu_beat_v_12).as<float>();
                        const Tensor<uint16_t, Position::UB> view_388 = ub_h_q.get(add_231).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_21 = ub_h_q.get(add_231).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_218.ptr(), slot_218.ptr(), sh_gu_f32_21.ptr(),
                            sh_gu_f32_21.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_21.ptr(), ub_h_s3.ptr(),
                            (int32_t)(local_vm1));
                        const Tensor<uint8_t, Position::UB> view_389 = ub_h_sp.get(add_231);
                        const Tensor<uint32_t, Position::UB> view_390 = ub_h_sp.get(add_231).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_391 = ub_h_sp.get(add_231).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(
                            ub_h_s2_u32.ptr(), ub_h_s3_u32.ptr(), view_391.ptr(), (int32_t)(local_vm1));
                    }
                    ev_h_ready.set();
                    VEC_READY<PIPE_V>(1);
                    const int32_t gu_beat_v_13 = gu_beat_v_12 + 1;
                    ev_h_ready.wait();
                    if (cmp_166) {
                        const Tensor<uint8_t, Position::UB> slot_221 = ub_h_q.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> slot_222 = ub_h_sp.get(h_slot_v_carry_6);
                        const int32_t add_233 = h_base0 + p_sh_1;
                        const GMTensor<uint8_t> view_392 = sh_h_ws[((add_233 * 32768) + (sb_sh_row * 256))];
                        const Tensor<uint8_t, Position::UB> view_393 = ub_h_q.get(h_slot_v_carry_6);
                        ub_to_gm_pad(view_392, view_393, 1, local_vm0 * 256, 0, 0, 4);
                        const GMTensor<uint8_t> view_394 = sh_scale_ws[((add_233 * 1024) + (sb_sh_row * 8))];
                        const Tensor<uint8_t, Position::UB> view_395 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> view_396 = ub_h_sp.get(h_slot_v_carry_6);
                        const Tensor<uint8_t, Position::UB> view_397 = ub_h_sp.get(h_slot_v_carry_6);
                        ub_to_gm_pad(view_394, view_397, 1, local_vm0 * 8, 0, 0, 4);
                    }
                    ev_h_valid.set();
                    ev_h_ready.wait();
                    if (cmp_167) {
                        const int32_t add_236 = h_slot_v_carry_6 + 1;
                        const Tensor<uint8_t, Position::UB> slot_223 = ub_h_q.get(add_236);
                        const Tensor<uint8_t, Position::UB> slot_224 = ub_h_sp.get(add_236);
                        const int32_t add_238 = h_base1 + p_sh_1;
                        const GMTensor<uint8_t> view_398 = sh_h_ws[((add_238 * 32768) + (sb_sh_row * 256))];
                        const Tensor<uint8_t, Position::UB> view_399 = ub_h_q.get(add_236);
                        ub_to_gm_pad(view_398, view_399, 1, local_vm1 * 256, 0, 0, 4);
                        const GMTensor<uint8_t> view_400 = sh_scale_ws[((add_238 * 1024) + (sb_sh_row * 8))];
                        const Tensor<uint8_t, Position::UB> view_401 = ub_h_sp.get(add_236);
                        const Tensor<uint8_t, Position::UB> view_402 = ub_h_sp.get(add_236);
                        const Tensor<uint8_t, Position::UB> view_403 = ub_h_sp.get(add_236);
                        ub_to_gm_pad(view_400, view_403, 1, local_vm1 * 8, 0, 0, 4);
                    }
                    ev_h_valid.set();
                    const int32_t h_slot_v_20 = h_slot_v_carry_6 + 2;
                    const bool cmp_170 = q_done_5 < nb_tot_2;
                    int32_t q_done_8_state = 0;
                    int32_t scat_step_12_state = 0;
                    int32_t xf_done_6_state = 0;
                    if (cmp_170) {
                        int32_t q_done_7_state = 0;
                        if (cmp_170) {
                            const int32_t n_step_2 = Min(8, nb_tot_2 - q_done_5);
                            for (int32_t bi_step_2 = 0; bi_step_2 < n_step_2; bi_step_2 += 1) {
                                const int32_t bi_2 = q_done_5 + bi_step_2;
                                const bool cmp_172 = bi_2 < nb_a_2;
                                int32_t r_cur_11_state = 0;
                                int32_t rn_13_state = 0;
                                if (cmp_172) {
                                    const int32_t r_off_4 = bi_2 * 2;
                                    const int32_t r_cur_9 = r_lo_a_2 + r_off_4;
                                    const int32_t rn_11 = Min(2, local_a_2 - r_off_4);
                                    r_cur_11_state = r_cur_9;
                                    rn_13_state = rn_11;
                                } else {
                                    const int32_t r_off_5 = (bi_2 - nb_a_2) * 2;
                                    const int32_t r_cur_10 = r_lo_b_3 + r_off_5;
                                    const int32_t rn_12 = Min(2, local_b_3 - r_off_5);
                                    r_cur_11_state = r_cur_10;
                                    rn_13_state = rn_12;
                                }
                                const int32_t r_cur_11 = (int32_t)(r_cur_11_state);
                                const int32_t rn_13 = (int32_t)(rn_13_state);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_225 = ub_work.slot[1];
                                const Tensor<bfloat16_t, Position::UB> view_404 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_405 = x_shared[(r_cur_11 * 6144)];
                                const int32_t mul_116 = rn_13 * 6144;
                                gm_to_ub_pad(view_404, view_405, 1, mul_116 * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_226 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                    slot_226.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_13 * 24));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_406 = x_shared_e4m3[(r_cur_11 * 6144)];
                                ub_to_gm_pad(view_406, shq_out_u8, 1, mul_116, 0, 0);
                                const GMTensor<uint8_t> view_407 = x_shared_scale[(r_cur_11 * 192)];
                                ub_to_gm_pad(view_407, shq_sc_2x192, 1, rn_13 * 192, 0, 0);
                                ev_hs_valid.set();
                            }
                            q_done_7_state = q_done_5 + n_step_2;
                        } else {
                            q_done_7_state = q_done_5;
                        }
                        q_done_8_state = (int32_t)(q_done_7_state);
                        scat_step_12_state = scat_step_6;
                        xf_done_6_state = xf_done_3;
                    } else {
                        const bool cmp_173 = xf_done_3 < n_xf_b;
                        int32_t scat_step_11_state = 0;
                        int32_t xf_done_5_state = 0;
                        if (cmp_173) {
                            const int32_t n_xstep_1 = Min(16, n_xf_b - xf_done_3);
                            for (int32_t xi_step_1 = 0; xi_step_1 < n_xstep_1; xi_step_1 += 1) {
                                const int32_t xi_1 = xf_done_3 + xi_step_1;
                                const int32_t r0_2 = xf_r_lo + (xi_1 * 24);
                                const int32_t rn_14 = Min(24, xf_r_hi - r0_2);
                                const int64_t r0_64_1 = (int64_t)(r0_2);
                                const int64_t rn_64_1 = (int64_t)(rn_14);
                                ev_s0_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_227 = ub_work.slot[1];
                                const GMTensor<bfloat16_t> view_408 = x_flat[(r0_64_1 * 512)];
                                gm_to_ub_pad(slot_227, view_408, 1, (rn_14 * 512) * 2, 0, 0, false, 0, 4);
                                ev_s0_ready.set();
                                ev_s0_ready.wait();
                                ev_hs_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_228 = ub_work.slot[1];
                                ascrip::vf_mx_quant_bf16_to_mx8_544(
                                    slot_228.ptr(), xf_mx8_u16.ptr(), xf_mx8_u8.ptr(), (int32_t)(rn_14));
                                ev_s0_valid.set();
                                ev_hs_ready.set();
                                ev_hs_ready.wait();
                                const GMTensor<uint8_t> view_409 = x_flat_mx8[(r0_64_1 * 544)];
                                ub_to_gm_pad(view_409, xf_mx8_u8, 1, rn_14 * 544, 0, 0, 4);
                                ev_hs_valid.set();
                            }
                            const int32_t xf_done_4 = xf_done_3 + n_xstep_1;
                            scat_step_11_state = scat_step_6;
                            xf_done_5_state = xf_done_4;
                        } else {
                            const bool cmp_174 = scat_step_6 == 0;
                            int32_t scat_step_10_state = 0;
                            if (cmp_174) {
                                simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                    expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                    (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                    (int32_t)(T_cap));
                                scat_step_10_state = 1;
                            } else {
                                const bool cmp_175 = scat_step_6 <= (H * 16);
                                int32_t scat_step_9_state = 0;
                                if (cmp_175) {
                                    const int32_t idx_sc_1 = scat_step_6 - 1;
                                    const int32_t idiv_253 = idx_sc_1 / 16;
                                    const int32_t idiv_254 = idx_sc_1 % 16;
                                    const bool idiv_255 = idiv_254 != 0;
                                    const bool idiv_256 = idx_sc_1 < 0;
                                    const bool idiv_258 = idiv_256 != false;
                                    const bool idiv_259 = idiv_255 && idiv_258;
                                    const int32_t idiv_260 = (idiv_259) ? (1) : (0);
                                    const int32_t h_sc_1 = idiv_253 - idiv_260;
                                    const int32_t sl_sc_1 = idx_sc_1 & 15;
                                    const int32_t idiv_261 = n_route_elems / 16;
                                    const int32_t idiv_262 = n_route_elems % 16;
                                    const bool idiv_263 = idiv_262 != 0;
                                    const bool idiv_264 = n_route_elems < 0;
                                    const bool idiv_266 = idiv_264 == false;
                                    const bool idiv_267 = idiv_263 && idiv_266;
                                    const int32_t idiv_268 = (idiv_267) ? (1) : (0);
                                    const int32_t sc_sz_1 = idiv_261 + idiv_268;
                                    const int32_t i_lo_sc_1 = Min(sl_sc_1 * sc_sz_1, n_route_elems);
                                    const int32_t i_hi_sc_1 = Min(i_lo_sc_1 + sc_sz_1, n_route_elems);
                                    const bool cmp_176 = sl_sc_1 == 0;
                                    int32_t is_first_sc_5_state = 0;
                                    if (cmp_176) {
                                        is_first_sc_5_state = 1;
                                    } else {
                                        is_first_sc_5_state = 0;
                                    }
                                    const int32_t is_first_sc_5 = (int32_t)(is_first_sc_5_state);
                                    const bool cmp_177 = i_hi_sc_1 >= n_route_elems;
                                    int32_t is_last_sc_5_state = 0;
                                    if (cmp_177) {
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
                                    scat_step_9_state = scat_step_6 + 1;
                                } else {
                                    scat_step_9_state = scat_step_6;
                                }
                                scat_step_10_state = (int32_t)(scat_step_9_state);
                            }
                            scat_step_11_state = (int32_t)(scat_step_10_state);
                            xf_done_5_state = xf_done_3;
                        }
                        const int32_t scat_step_11 = (int32_t)(scat_step_11_state);
                        const int32_t xf_done_5 = (int32_t)(xf_done_5_state);
                        q_done_8_state = q_done_5;
                        scat_step_12_state = scat_step_11;
                        xf_done_6_state = xf_done_5;
                    }
                    const int32_t q_done_8 = (int32_t)(q_done_8_state);
                    const int32_t scat_step_12 = (int32_t)(scat_step_12_state);
                    const int32_t xf_done_6 = (int32_t)(xf_done_6_state);
                    const bool cmp_179 = has_next_w_2 != 0;
                    int32_t wave_next_sent_9_state = 0;
                    if (cmp_179) {
                        const bool cmp_180 = wave_next_sent_5 == 0;
                        int32_t wave_next_sent_8_state = 0;
                        if (cmp_180) {
                            const bool cmp_181 = q_done_8 >= nb_tot_2;
                            int32_t wave_next_sent_7_state = 0;
                            if (cmp_181) {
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
                    q_done_9_state = q_done_8;
                    scat_step_13_state = scat_step_12;
                    wave_next_sent_10_state = wave_next_sent_9;
                    xf_done_7_state = xf_done_6;
                }
                const int32_t gu_beat_v_14 = (int32_t)(gu_beat_v_14_state);
                const int32_t h_slot_v_21 = (int32_t)(h_slot_v_21_state);
                const int32_t q_done_9 = (int32_t)(q_done_9_state);
                const int32_t scat_step_13 = (int32_t)(scat_step_13_state);
                const int32_t wave_next_sent_10 = (int32_t)(wave_next_sent_10_state);
                const int32_t xf_done_7 = (int32_t)(xf_done_7_state);
                gu_beat_v_18_state = gu_beat_v_14;
                h_slot_v_25_state = h_slot_v_21;
                q_done_15_state = q_done_9;
                scat_step_22_state = scat_step_13;
                wave_next_sent_17_state = wave_next_sent_10;
                xf_done_13_state = xf_done_7;
            } else {
                const int32_t m_end_1 = (m0_idx_12 + 1) + has_m1_15;
                int32_t gu_beat_v_17_state = gu_beat_v_carry_3;
                int32_t h_slot_v_24_state = h_slot_v_carry_5;
                int32_t q_done_14_state = q_done_2;
                int32_t scat_step_21_state = scat_step_carry;
                int32_t wave_next_sent_16_state = wave_next_sent_1;
                int32_t xf_done_12_state = xf_done_carry;
                for (int32_t m_idx_1 = m0_idx_12; m_idx_1 < m_end_1; m_idx_1 += 1) {
                    const int32_t gu_beat_v_carry_5 = (int32_t)(gu_beat_v_17_state);
                    const int32_t h_slot_v_carry_7 = (int32_t)(h_slot_v_24_state);
                    const int32_t q_done_carry_1 = (int32_t)(q_done_14_state);
                    const int32_t scat_step_carry_2 = (int32_t)(scat_step_21_state);
                    const int32_t wave_next_sent_carry_1 = (int32_t)(wave_next_sent_16_state);
                    const int32_t xf_done_carry_2 = (int32_t)(xf_done_12_state);
                    const int32_t sh_tid_12 = ((G - 1) - gid) + (m_idx_1 * G);
                    const bool cmp_182 = sh_tid_12 < t0_sh;
                    int32_t vm_64_state = 0;
                    if (cmp_182) {
                        const int32_t row_start_60 = sh_tid_12 * 128;
                        vm_64_state = Min(128, M0 - row_start_60);
                    } else {
                        const bool cmp_183 = sh_tid_12 < (t0_sh + t1_sh);
                        int32_t vm_63_state = 0;
                        if (cmp_183) {
                            const int32_t local_t_24 = sh_tid_12 - t0_sh;
                            const int32_t row_start_61 = M0 + (local_t_24 * 128);
                            vm_63_state = Min(128, (M0 + M1) - row_start_61);
                        } else {
                            const int32_t local_t_25 = (sh_tid_12 - t0_sh) - t1_sh;
                            const int32_t add_250 = M0 + M1;
                            const int32_t row_start_62 = add_250 + (local_t_25 * 128);
                            vm_63_state = Min(128, (add_250 + M2) - row_start_62);
                        }
                        vm_64_state = (int32_t)(vm_63_state);
                    }
                    const int32_t vm_64 = (int32_t)(vm_64_state);
                    const int32_t local_vm_sh = Min(64, Max(vm_64 - sb_sh_row, 0));
                    const int32_t h_base = ((gid * M_max) + m_idx_1) * n_sh_h_chunks;
                    const bool cmp_184 = w_sh_1 == 0;
                    int32_t p_start_s_2_state = 0;
                    if (cmp_184) {
                        const bool cmp_185 = m_idx_1 == m0_idx_12;
                        int32_t p_start_s_1_state = 0;
                        if (cmp_185) {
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
                    int32_t q_done_13_state = q_done_carry_1;
                    int32_t scat_step_20_state = scat_step_carry_2;
                    int32_t wave_next_sent_15_state = wave_next_sent_carry_1;
                    int32_t xf_done_11_state = xf_done_carry_2;
                    for (int32_t p_sh_2 = p_start_s_2; p_sh_2 < n_sh_h_chunks; p_sh_2 += 1) {
                        const int32_t gu_beat_v_carry_6 = (int32_t)(gu_beat_v_16_state);
                        const int32_t h_slot_v_carry_8 = (int32_t)(h_slot_v_23_state);
                        const int32_t q_done_carry_2 = (int32_t)(q_done_13_state);
                        const int32_t scat_step_carry_3 = (int32_t)(scat_step_20_state);
                        const int32_t wave_next_sent_carry_2 = (int32_t)(wave_next_sent_15_state);
                        const int32_t xf_done_carry_3 = (int32_t)(xf_done_11_state);
                        WAIT_CUBE<PIPE_S>(1);
                        ev_h_valid.wait();
                        const bool cmp_186 = local_vm_sh > 0;
                        if (cmp_186) {
                            const Tensor<bfloat16_t, Position::UB> slot_229 = ub_cv_g.get(gu_beat_v_carry_6);
                            const Tensor<uint8_t, Position::UB> slot_230 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<float, Position::UB> view_410 = ub_cv_g.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_22 = ub_cv_g.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<uint16_t, Position::UB> view_411 = ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_22 =
                                ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half(slot_229.ptr(), slot_229.ptr(), sh_gu_f32_22.ptr(),
                                sh_gu_f32_22.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_22.ptr(), ub_h_s0.ptr(),
                                (int32_t)(local_vm_sh));
                            const Tensor<bfloat16_t, Position::UB> slot_231 = ub_cv_u.get(gu_beat_v_carry_6);
                            const Tensor<uint8_t, Position::UB> slot_232 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> slot_233 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<float, Position::UB> view_412 = ub_cv_u.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<float, Position::UB> sh_gu_f32_23 = ub_cv_u.get(gu_beat_v_carry_6).as<float>();
                            const Tensor<uint16_t, Position::UB> view_413 = ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            const Tensor<uint16_t, Position::UB> out_q_u16_23 =
                                ub_h_q.get(h_slot_v_carry_8).as<uint16_t>();
                            ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_1(slot_231.ptr(), slot_231.ptr(),
                                sh_gu_f32_23.ptr(), sh_gu_f32_23.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_23.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm_sh));
                            const Tensor<uint8_t, Position::UB> view_414 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint32_t, Position::UB> view_415 =
                                ub_h_sp.get(h_slot_v_carry_8).as<uint32_t>();
                            const Tensor<uint32_t, Position::UB> view_416 =
                                ub_h_sp.get(h_slot_v_carry_8).as<uint32_t>();
                            ascrip::vf_mx_zip_s4_to_s8(
                                ub_h_s0_u32.ptr(), ub_h_s1_u32.ptr(), view_416.ptr(), (int32_t)(local_vm_sh));
                        }
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        const int32_t gu_beat_v_15 = gu_beat_v_carry_6 + 1;
                        ev_h_ready.wait();
                        if (cmp_186) {
                            const Tensor<uint8_t, Position::UB> slot_234 = ub_h_q.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> slot_235 = ub_h_sp.get(h_slot_v_carry_8);
                            const int32_t add_254 = h_base + p_sh_2;
                            const GMTensor<uint8_t> view_417 = sh_h_ws[((add_254 * 32768) + (sb_sh_row * 256))];
                            const Tensor<uint8_t, Position::UB> view_418 = ub_h_q.get(h_slot_v_carry_8);
                            ub_to_gm_pad(view_417, view_418, 1, local_vm_sh * 256, 0, 0, 4);
                            const GMTensor<uint8_t> view_419 = sh_scale_ws[((add_254 * 1024) + (sb_sh_row * 8))];
                            const Tensor<uint8_t, Position::UB> view_420 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> view_421 = ub_h_sp.get(h_slot_v_carry_8);
                            const Tensor<uint8_t, Position::UB> view_422 = ub_h_sp.get(h_slot_v_carry_8);
                            ub_to_gm_pad(view_419, view_422, 1, local_vm_sh * 8, 0, 0, 4);
                        }
                        ev_h_valid.set();
                        const int32_t h_slot_v_22 = h_slot_v_carry_8 + 1;
                        const bool cmp_188 = q_done_carry_2 < nb_tot_2;
                        int32_t q_done_12_state = 0;
                        int32_t scat_step_19_state = 0;
                        int32_t xf_done_10_state = 0;
                        if (cmp_188) {
                            int32_t q_done_11_state = 0;
                            if (cmp_188) {
                                const int32_t n_step_3 = Min(8, nb_tot_2 - q_done_carry_2);
                                for (int32_t bi_step_3 = 0; bi_step_3 < n_step_3; bi_step_3 += 1) {
                                    const int32_t bi_3 = q_done_carry_2 + bi_step_3;
                                    const bool cmp_190 = bi_3 < nb_a_2;
                                    int32_t r_cur_15_state = 0;
                                    int32_t rn_18_state = 0;
                                    if (cmp_190) {
                                        const int32_t r_off_6 = bi_3 * 2;
                                        const int32_t r_cur_13 = r_lo_a_2 + r_off_6;
                                        const int32_t rn_16 = Min(2, local_a_2 - r_off_6);
                                        r_cur_15_state = r_cur_13;
                                        rn_18_state = rn_16;
                                    } else {
                                        const int32_t r_off_7 = (bi_3 - nb_a_2) * 2;
                                        const int32_t r_cur_14 = r_lo_b_3 + r_off_7;
                                        const int32_t rn_17 = Min(2, local_b_3 - r_off_7);
                                        r_cur_15_state = r_cur_14;
                                        rn_18_state = rn_17;
                                    }
                                    const int32_t r_cur_15 = (int32_t)(r_cur_15_state);
                                    const int32_t rn_18 = (int32_t)(rn_18_state);
                                    ev_s0_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_236 = ub_work.slot[1];
                                    const Tensor<bfloat16_t, Position::UB> view_423 = ub_work.slot[1];
                                    const GMTensor<bfloat16_t> view_424 = x_shared[(r_cur_15 * 6144)];
                                    const int32_t mul_132 = rn_18 * 6144;
                                    gm_to_ub_pad(view_423, view_424, 1, mul_132 * 2, 0, 0, false, 0, 4);
                                    ev_s0_ready.set();
                                    ev_s0_ready.wait();
                                    ev_hs_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_237 = ub_work.slot[1];
                                    ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                        slot_237.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_18 * 24));
                                    ev_s0_valid.set();
                                    ev_hs_ready.set();
                                    ev_hs_ready.wait();
                                    const GMTensor<uint8_t> view_425 = x_shared_e4m3[(r_cur_15 * 6144)];
                                    ub_to_gm_pad(view_425, shq_out_u8, 1, mul_132, 0, 0);
                                    const GMTensor<uint8_t> view_426 = x_shared_scale[(r_cur_15 * 192)];
                                    ub_to_gm_pad(view_426, shq_sc_2x192, 1, rn_18 * 192, 0, 0);
                                    ev_hs_valid.set();
                                }
                                q_done_11_state = q_done_carry_2 + n_step_3;
                            } else {
                                q_done_11_state = q_done_carry_2;
                            }
                            q_done_12_state = (int32_t)(q_done_11_state);
                            scat_step_19_state = scat_step_carry_3;
                            xf_done_10_state = xf_done_carry_3;
                        } else {
                            const bool cmp_191 = xf_done_carry_3 < n_xf_b;
                            int32_t scat_step_18_state = 0;
                            int32_t xf_done_9_state = 0;
                            if (cmp_191) {
                                const int32_t n_xstep_2 = Min(16, n_xf_b - xf_done_carry_3);
                                for (int32_t xi_step_2 = 0; xi_step_2 < n_xstep_2; xi_step_2 += 1) {
                                    const int32_t xi_2 = xf_done_carry_3 + xi_step_2;
                                    const int32_t r0_3 = xf_r_lo + (xi_2 * 24);
                                    const int32_t rn_19 = Min(24, xf_r_hi - r0_3);
                                    const int64_t r0_64_2 = (int64_t)(r0_3);
                                    const int64_t rn_64_2 = (int64_t)(rn_19);
                                    ev_s0_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_238 = ub_work.slot[1];
                                    const GMTensor<bfloat16_t> view_427 = x_flat[(r0_64_2 * 512)];
                                    gm_to_ub_pad(slot_238, view_427, 1, (rn_19 * 512) * 2, 0, 0, false, 0, 4);
                                    ev_s0_ready.set();
                                    ev_s0_ready.wait();
                                    ev_hs_valid.wait();
                                    const Tensor<bfloat16_t, Position::UB> slot_239 = ub_work.slot[1];
                                    ascrip::vf_mx_quant_bf16_to_mx8_544(
                                        slot_239.ptr(), xf_mx8_u16.ptr(), xf_mx8_u8.ptr(), (int32_t)(rn_19));
                                    ev_s0_valid.set();
                                    ev_hs_ready.set();
                                    ev_hs_ready.wait();
                                    const GMTensor<uint8_t> view_428 = x_flat_mx8[(r0_64_2 * 544)];
                                    ub_to_gm_pad(view_428, xf_mx8_u8, 1, rn_19 * 544, 0, 0, 4);
                                    ev_hs_valid.set();
                                }
                                const int32_t xf_done_8 = xf_done_carry_3 + n_xstep_2;
                                scat_step_18_state = scat_step_carry_3;
                                xf_done_9_state = xf_done_8;
                            } else {
                                const bool cmp_192 = scat_step_carry_3 == 0;
                                int32_t scat_step_17_state = 0;
                                if (cmp_192) {
                                    simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(),
                                        expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                        (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                        (int32_t)(T_cap));
                                    scat_step_17_state = 1;
                                } else {
                                    const bool cmp_193 = scat_step_carry_3 <= (H * 16);
                                    int32_t scat_step_16_state = 0;
                                    if (cmp_193) {
                                        const int32_t idx_sc_2 = scat_step_carry_3 - 1;
                                        const int32_t idiv_269 = idx_sc_2 / 16;
                                        const int32_t idiv_270 = idx_sc_2 % 16;
                                        const bool idiv_271 = idiv_270 != 0;
                                        const bool idiv_272 = idx_sc_2 < 0;
                                        const bool idiv_274 = idiv_272 != false;
                                        const bool idiv_275 = idiv_271 && idiv_274;
                                        const int32_t idiv_276 = (idiv_275) ? (1) : (0);
                                        const int32_t h_sc_2 = idiv_269 - idiv_276;
                                        const int32_t sl_sc_2 = idx_sc_2 & 15;
                                        const int32_t idiv_277 = n_route_elems / 16;
                                        const int32_t idiv_278 = n_route_elems % 16;
                                        const bool idiv_279 = idiv_278 != 0;
                                        const bool idiv_280 = n_route_elems < 0;
                                        const bool idiv_282 = idiv_280 == false;
                                        const bool idiv_283 = idiv_279 && idiv_282;
                                        const int32_t idiv_284 = (idiv_283) ? (1) : (0);
                                        const int32_t sc_sz_2 = idiv_277 + idiv_284;
                                        const int32_t i_lo_sc_2 = Min(sl_sc_2 * sc_sz_2, n_route_elems);
                                        const int32_t i_hi_sc_2 = Min(i_lo_sc_2 + sc_sz_2, n_route_elems);
                                        const bool cmp_194 = sl_sc_2 == 0;
                                        int32_t is_first_sc_8_state = 0;
                                        if (cmp_194) {
                                            is_first_sc_8_state = 1;
                                        } else {
                                            is_first_sc_8_state = 0;
                                        }
                                        const int32_t is_first_sc_8 = (int32_t)(is_first_sc_8_state);
                                        const bool cmp_195 = i_hi_sc_2 >= n_route_elems;
                                        int32_t is_last_sc_8_state = 0;
                                        if (cmp_195) {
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
                                        scat_step_16_state = scat_step_carry_3 + 1;
                                    } else {
                                        scat_step_16_state = scat_step_carry_3;
                                    }
                                    scat_step_17_state = (int32_t)(scat_step_16_state);
                                }
                                scat_step_18_state = (int32_t)(scat_step_17_state);
                                xf_done_9_state = xf_done_carry_3;
                            }
                            const int32_t scat_step_18 = (int32_t)(scat_step_18_state);
                            const int32_t xf_done_9 = (int32_t)(xf_done_9_state);
                            q_done_12_state = q_done_carry_2;
                            scat_step_19_state = scat_step_18;
                            xf_done_10_state = xf_done_9;
                        }
                        const int32_t q_done_12 = (int32_t)(q_done_12_state);
                        const int32_t scat_step_19 = (int32_t)(scat_step_19_state);
                        const int32_t xf_done_10 = (int32_t)(xf_done_10_state);
                        const bool cmp_197 = has_next_w_2 != 0;
                        int32_t wave_next_sent_14_state = 0;
                        if (cmp_197) {
                            const bool cmp_198 = wave_next_sent_carry_2 == 0;
                            int32_t wave_next_sent_13_state = 0;
                            if (cmp_198) {
                                const bool cmp_199 = q_done_12 >= nb_tot_2;
                                int32_t wave_next_sent_12_state = 0;
                                if (cmp_199) {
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
                        q_done_13_state = q_done_12;
                        scat_step_20_state = scat_step_19;
                        wave_next_sent_15_state = wave_next_sent_14;
                        xf_done_11_state = xf_done_10;
                    }
                    const int32_t gu_beat_v_16 = (int32_t)(gu_beat_v_16_state);
                    const int32_t h_slot_v_23 = (int32_t)(h_slot_v_23_state);
                    const int32_t q_done_13 = (int32_t)(q_done_13_state);
                    const int32_t scat_step_20 = (int32_t)(scat_step_20_state);
                    const int32_t wave_next_sent_15 = (int32_t)(wave_next_sent_15_state);
                    const int32_t xf_done_11 = (int32_t)(xf_done_11_state);
                    gu_beat_v_17_state = gu_beat_v_16;
                    h_slot_v_24_state = h_slot_v_23;
                    q_done_14_state = q_done_13;
                    scat_step_21_state = scat_step_20;
                    wave_next_sent_16_state = wave_next_sent_15;
                    xf_done_12_state = xf_done_11;
                }
                const int32_t gu_beat_v_17 = (int32_t)(gu_beat_v_17_state);
                const int32_t h_slot_v_24 = (int32_t)(h_slot_v_24_state);
                const int32_t q_done_14 = (int32_t)(q_done_14_state);
                const int32_t scat_step_21 = (int32_t)(scat_step_21_state);
                const int32_t wave_next_sent_16 = (int32_t)(wave_next_sent_16_state);
                const int32_t xf_done_12 = (int32_t)(xf_done_12_state);
                gu_beat_v_18_state = gu_beat_v_17;
                h_slot_v_25_state = h_slot_v_24;
                q_done_15_state = q_done_14;
                scat_step_22_state = scat_step_21;
                wave_next_sent_17_state = wave_next_sent_16;
                xf_done_13_state = xf_done_12;
            }
            const int32_t gu_beat_v_18 = (int32_t)(gu_beat_v_18_state);
            const int32_t h_slot_v_25 = (int32_t)(h_slot_v_25_state);
            const int32_t q_done_15 = (int32_t)(q_done_15_state);
            const int32_t scat_step_22 = (int32_t)(scat_step_22_state);
            const int32_t wave_next_sent_17 = (int32_t)(wave_next_sent_17_state);
            const int32_t xf_done_13 = (int32_t)(xf_done_13_state);
            if (has_next_w_2 != 0) {
                if (wave_next_sent_17 == 0) {
                    if (q_done_15 < nb_tot_2) {
                        const int32_t n_step_4 = Min(64, nb_tot_2 - q_done_15);
                        for (int32_t bi_step_4 = 0; bi_step_4 < n_step_4; bi_step_4 += 1) {
                            const int32_t bi_4 = q_done_15 + bi_step_4;
                            const bool cmp_203 = bi_4 < nb_a_2;
                            int32_t r_cur_19_state = 0;
                            int32_t rn_23_state = 0;
                            if (cmp_203) {
                                const int32_t r_off_8 = bi_4 * 2;
                                const int32_t r_cur_17 = r_lo_a_2 + r_off_8;
                                const int32_t rn_21 = Min(2, local_a_2 - r_off_8);
                                r_cur_19_state = r_cur_17;
                                rn_23_state = rn_21;
                            } else {
                                const int32_t r_off_9 = (bi_4 - nb_a_2) * 2;
                                const int32_t r_cur_18 = r_lo_b_3 + r_off_9;
                                const int32_t rn_22 = Min(2, local_b_3 - r_off_9);
                                r_cur_19_state = r_cur_18;
                                rn_23_state = rn_22;
                            }
                            const int32_t r_cur_19 = (int32_t)(r_cur_19_state);
                            const int32_t rn_23 = (int32_t)(rn_23_state);
                            ev_s0_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_240 = ub_work.slot[1];
                            const Tensor<bfloat16_t, Position::UB> view_429 = ub_work.slot[1];
                            const GMTensor<bfloat16_t> view_430 = x_shared[(r_cur_19 * 6144)];
                            const int32_t mul_142 = rn_23 * 6144;
                            gm_to_ub_pad(view_429, view_430, 1, mul_142 * 2, 0, 0, false, 0, 4);
                            ev_s0_ready.set();
                            ev_s0_ready.wait();
                            ev_hs_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_241 = ub_work.slot[1];
                            ascrip::vf_mx_quant_bf16_to_mxfp8_256_1(
                                slot_241.ptr(), shq_out_u16.ptr(), shq_sc_48x8.ptr(), (int32_t)(rn_23 * 24));
                            ev_s0_valid.set();
                            ev_hs_ready.set();
                            ev_hs_ready.wait();
                            const GMTensor<uint8_t> view_431 = x_shared_e4m3[(r_cur_19 * 6144)];
                            ub_to_gm_pad(view_431, shq_out_u8, 1, mul_142, 0, 0);
                            const GMTensor<uint8_t> view_432 = x_shared_scale[(r_cur_19 * 192)];
                            ub_to_gm_pad(view_432, shq_sc_2x192, 1, rn_23 * 192, 0, 0);
                            ev_hs_valid.set();
                        }
                    }
                    VEC_READY<PIPE_MTE3>(8);
                }
            }
            gu_beat_v_19_state = gu_beat_v_18;
            h_slot_v_26_state = h_slot_v_25;
            scat_step_23_state = scat_step_22;
            xf_done_14_state = xf_done_13;
        }
        const int32_t h_slot_v_26 = (int32_t)(h_slot_v_26_state);
        const int32_t scat_step_23 = (int32_t)(scat_step_23_state);
        const int32_t xf_done_14 = (int32_t)(xf_done_14_state);
        const bool cmp_204 = (h_slot_v_26 & 1) != 0;
        int32_t h_slot_v_28_state = 0;
        if (cmp_204) {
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
        scat_step_24_state = scat_step_23;
        xf_done_15_state = xf_done_14;
    } else {
        h_slot_v_29_state = h_slot_v_19;
        scat_step_24_state = 0;
        xf_done_15_state = 0;
    }
    const int32_t h_slot_v_29 = (int32_t)(h_slot_v_29_state);
    const int32_t scat_step_24 = (int32_t)(scat_step_24_state);
    const int32_t xf_done_15 = (int32_t)(xf_done_15_state);
    const int32_t rem_xf_b = n_xf_b - xf_done_15;
    if (rem_xf_b > 0) {
        const int32_t r_x0 = xf_r_lo + (xf_done_15 * 24);
        const int32_t rn_x0 = Min(24, xf_r_hi - r_x0);
        const int64_t r_x0_64 = (int64_t)(r_x0);
        const int64_t rn_x0_64 = (int64_t)(rn_x0);
        ev_gu_valid.wait();
        const Tensor<bfloat16_t, Position::UB> slot_242 = ub_work.get(gu_slot_v_8);
        const GMTensor<bfloat16_t> view_433 = x_flat[(r_x0_64 * 512)];
        gm_to_ub_pad(slot_242, view_433, 1, (rn_x0 * 512) * 2, 0, 0, false, 0, 4);
        ev_gu_ready.set();
        const int32_t sub_266 = rem_xf_b - 1;
        int32_t gu_slot_v_10_state = gu_slot_v_8;
        int32_t h_slot_v_31_state = h_slot_v_29;
        for (int32_t xb_rel = 0; xb_rel < sub_266; xb_rel += 1) {
            const int32_t gu_slot_v_carry_2 = (int32_t)(gu_slot_v_10_state);
            const int32_t h_slot_v_carry_9 = (int32_t)(h_slot_v_31_state);
            const int32_t xb = xf_done_15 + xb_rel;
            const int32_t r_nxt_1 = xf_r_lo + ((xb + 1) * 24);
            const int32_t rn_nxt_1 = Min(24, xf_r_hi - r_nxt_1);
            const int64_t r_nxt_64 = (int64_t)(r_nxt_1);
            const int64_t rn_nxt_64 = (int64_t)(rn_nxt_1);
            ev_gu_valid.wait();
            const int32_t add_268 = gu_slot_v_carry_2 + 1;
            const Tensor<bfloat16_t, Position::UB> slot_243 = ub_work.get(add_268);
            const GMTensor<bfloat16_t> view_434 = x_flat[(r_nxt_64 * 512)];
            gm_to_ub_pad(slot_243, view_434, 1, (rn_nxt_1 * 512) * 2, 0, 0, false, 0, 4);
            ev_gu_ready.set();
            const int32_t r0_4 = xf_r_lo + (xb * 24);
            const int32_t rn_24 = Min(24, xf_r_hi - r0_4);
            const int64_t r0_64_3 = (int64_t)(r0_4);
            const int64_t rn_64_3 = (int64_t)(rn_24);
            const Tensor<uint8_t, Position::UB> slot_244 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_435 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> dst_u8 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> slot_245 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint8_t, Position::UB> view_436 = ub_h_q.get(h_slot_v_carry_9);
            const Tensor<uint16_t, Position::UB> view_437 = ub_h_q.get(h_slot_v_carry_9).as<uint16_t>();
            const Tensor<uint16_t, Position::UB> dst_u16 = ub_h_q.get(h_slot_v_carry_9).as<uint16_t>();
            ev_gu_ready.wait();
            ev_h_valid.wait();
            const Tensor<bfloat16_t, Position::UB> slot_246 = ub_work.get(gu_slot_v_carry_2);
            ascrip::vf_mx_quant_bf16_to_mx8_544_1(slot_246.ptr(), dst_u16.ptr(), dst_u8.ptr(), (int32_t)(rn_24));
            ev_gu_valid.set();
            ev_h_ready.set();
            ev_h_ready.wait();
            const GMTensor<uint8_t> view_438 = x_flat_mx8[(r0_64_3 * 544)];
            ub_to_gm_pad(view_438, dst_u8, 1, rn_24 * 544, 0, 0, 4);
            ev_h_valid.set();
            const int32_t h_slot_v_30 = h_slot_v_carry_9 + 1;
            gu_slot_v_10_state = add_268;
            h_slot_v_31_state = h_slot_v_30;
        }
        const int32_t gu_slot_v_10 = (int32_t)(gu_slot_v_10_state);
        const int32_t h_slot_v_31 = (int32_t)(h_slot_v_31_state);
        const int32_t r_lst_1 = xf_r_lo + ((n_xf_b - 1) * 24);
        const int32_t rn_lst_1 = Min(24, xf_r_hi - r_lst_1);
        const int64_t r_lst_64 = (int64_t)(r_lst_1);
        const int64_t rn_lst_64 = (int64_t)(rn_lst_1);
        const Tensor<uint8_t, Position::UB> slot_247 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_439 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> dst_u8_lst = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> slot_248 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint8_t, Position::UB> view_440 = ub_h_q.get(h_slot_v_31);
        const Tensor<uint16_t, Position::UB> view_441 = ub_h_q.get(h_slot_v_31).as<uint16_t>();
        const Tensor<uint16_t, Position::UB> dst_u16_lst = ub_h_q.get(h_slot_v_31).as<uint16_t>();
        ev_gu_ready.wait();
        ev_h_valid.wait();
        const Tensor<bfloat16_t, Position::UB> slot_249 = ub_work.get(gu_slot_v_10);
        ascrip::vf_mx_quant_bf16_to_mx8_544_1(slot_249.ptr(), dst_u16_lst.ptr(), dst_u8_lst.ptr(), (int32_t)(rn_lst_1));
        ev_gu_valid.set();
        ev_h_ready.set();
        const int32_t gu_slot_v_11 = gu_slot_v_10 + 1;
        ev_h_ready.wait();
        const GMTensor<uint8_t> view_442 = x_flat_mx8[(r_lst_64 * 544)];
        ub_to_gm_pad(view_442, dst_u8_lst, 1, rn_lst_1 * 544, 0, 0, 4);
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
    const bool cmp_208 = scat_step_24 == 0;
    int32_t scat_step_26_state = 0;
    if (cmp_208) {
        simt::launch<ascrip::simt_mx_route_sched>(256, expert_counts.ptr(), expert_offsets.ptr(), tile_base_ws.ptr(),
            tile_sched.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
            (int32_t)(T_cap));
        scat_step_26_state = 1;
    } else {
        scat_step_26_state = scat_step_24;
    }
    const int32_t scat_step_26 = (int32_t)(scat_step_26_state);
    const int32_t idiv_285 = n_route_elems / 16;
    const int32_t idiv_286 = n_route_elems % 16;
    const bool idiv_287 = idiv_286 != 0;
    const bool idiv_288 = n_route_elems < 0;
    const bool idiv_290 = idiv_288 == false;
    const bool idiv_291 = idiv_287 && idiv_290;
    const int32_t idiv_292 = (idiv_291) ? (1) : (0);
    const int32_t sc_sz_rem = idiv_285 + idiv_292;
    const int32_t sub_274 = scat_step_26 - 1;
    const int32_t mul_154 = H * 16;
    for (int32_t sc_rem = sub_274; sc_rem < mul_154; sc_rem += 1) {
        const int32_t idiv_293 = sc_rem / 16;
        const int32_t idiv_294 = sc_rem % 16;
        const bool idiv_295 = idiv_294 != 0;
        const bool idiv_296 = sc_rem < 0;
        const bool idiv_298 = idiv_296 != false;
        const bool idiv_299 = idiv_295 && idiv_298;
        const int32_t idiv_300 = (idiv_299) ? (1) : (0);
        const int32_t h_rem = idiv_293 - idiv_300;
        const int32_t sl_rem = sc_rem & 15;
        const int32_t i_lo_rem = Min(sl_rem * sc_sz_rem, n_route_elems);
        const int32_t i_hi_rem = Min(i_lo_rem + sc_sz_rem, n_route_elems);
        const bool cmp_209 = sl_rem == 0;
        int32_t is_first_rem_2_state = 0;
        if (cmp_209) {
            is_first_rem_2_state = 1;
        } else {
            is_first_rem_2_state = 0;
        }
        const int32_t is_first_rem_2 = (int32_t)(is_first_rem_2_state);
        const bool cmp_210 = i_hi_rem >= n_route_elems;
        int32_t is_last_rem_2_state = 0;
        if (cmp_210) {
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
    const int32_t idiv_301 = S / V;
    const int32_t idiv_302 = S % V;
    const bool idiv_303 = idiv_302 != 0;
    const bool idiv_305 = V < 0;
    const bool idiv_306 = false == idiv_305;
    const bool idiv_307 = idiv_303 && idiv_306;
    const int32_t idiv_308 = (idiv_307) ? (1) : (0);
    const int32_t tokens_per_core = idiv_301 + idiv_308;
    const int32_t s_lo = Min(vid * tokens_per_core, S);
    const int32_t s_hi = Min((vid + 1) * tokens_per_core, S);
    const int32_t my_tokens = Max(0, s_hi - s_lo);
    const int32_t total_tiles = meta_out.load(0);
    const int32_t rem_tiles = Max(0, total_tiles - gid);
    const int32_t idiv_309 = rem_tiles / G;
    const int32_t idiv_310 = rem_tiles % G;
    const bool idiv_311 = idiv_310 != 0;
    const bool idiv_312 = rem_tiles < 0;
    const bool idiv_313 = G < 0;
    const bool idiv_314 = idiv_312 == idiv_313;
    const bool idiv_315 = idiv_311 && idiv_314;
    const int32_t idiv_316 = (idiv_315) ? (1) : (0);
    const int32_t n_my_tiles = idiv_309 + idiv_316;
    const int32_t head0_tiles = meta_out.load(3);
    const bool cmp_212 = H >= 2;
    int32_t enable_online_h0_4_state = 0;
    if (cmp_212) {
        const bool cmp_213 = head0_tiles > 0;
        int32_t enable_online_h0_3_state = 0;
        if (cmp_213) {
            const bool cmp_214 = (total_tiles - head0_tiles) >= G;
            int32_t enable_online_h0_2_state = 0;
            if (cmp_214) {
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
    const int32_t idiv_317 = max_12 / G;
    const int32_t idiv_318 = max_12 % G;
    const bool idiv_319 = idiv_318 != 0;
    const bool idiv_320 = max_12 < 0;
    const bool idiv_321 = G < 0;
    const bool idiv_322 = idiv_320 == idiv_321;
    const bool idiv_323 = idiv_319 && idiv_322;
    const int32_t idiv_324 = (idiv_323) ? (1) : (0);
    const int32_t h0_my_tiles = idiv_317 + idiv_324;
    const bool cmp_215 = n_my_tiles > 0;
    int32_t h0_ready_8_state = 0;
    int32_t h_ub_slot_12_state = 0;
    int32_t on_s_cur_3_state = 0;
    if (cmp_215) {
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
        const bool cmp_219 = local_vm_g0 > 0;
        int32_t h_ub_slot_4_state = 0;
        if (cmp_219) {
            const GMTensor<int32_t> view_443 = sorted_token_row[(m0_g0 + sb_row)];
            gm_to_ub_pad(ub_idx, view_443, 1, local_vm_g0 * 4, 0, 0);
            ev_idx_ready.set();
            ev_idx_ready.wait();
            int32_t h_ub_slot_3_state = 0;
            for (int32_t b0_i = 0; b0_i < 4; b0_i += 1) {
                const int32_t h_ub_slot_carry = (int32_t)(h_ub_slot_3_state);
                const int32_t b0_off = b0_i * 32;
                const int32_t b0_n = Min(32, Max(0, local_vm_g0 - b0_off));
                const bool cmp_220 = b0_n > 0;
                int32_t h_ub_slot_2_state = 0;
                if (cmp_220) {
                    ev_s0_valid.wait();
                    const int32_t n_q = b0_n >> 2;
                    for (int32_t q_i = 0; q_i < n_q; q_i += 1) {
                        const int32_t dst_r = q_i * 4;
                        const int32_t src_i = b0_off + dst_r;
                        const int64_t t0 = (int64_t)(ub_idx.load(src_i));
                        const int64_t t1 = (int64_t)(ub_idx.load(src_i + 1));
                        const int64_t t2 = (int64_t)(ub_idx.load(src_i + 2));
                        const int64_t t3 = (int64_t)(ub_idx.load(src_i + 3));
                        const Tensor<uint8_t, Position::UB> view_444 = ub_work.slot[1].as<uint8_t>()[(dst_r * 544)];
                        const GMTensor<uint8_t> view_445 = x_flat_mx8[(t0 * 544)];
                        gm_to_ub_pad(view_444, view_445, 1, 544, 0, 0, false, 0, 4);
                        const Tensor<uint8_t, Position::UB> view_446 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r + 1) * 544)];
                        const GMTensor<uint8_t> view_447 = x_flat_mx8[(t1 * 544)];
                        gm_to_ub_pad(view_446, view_447, 1, 544, 0, 0, false, 0, 4);
                        const Tensor<uint8_t, Position::UB> view_448 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r + 2) * 544)];
                        const GMTensor<uint8_t> view_449 = x_flat_mx8[(t2 * 544)];
                        gm_to_ub_pad(view_448, view_449, 1, 544, 0, 0, false, 0, 4);
                        const Tensor<uint8_t, Position::UB> view_450 =
                            ub_work.slot[1].as<uint8_t>()[((dst_r + 3) * 544)];
                        const GMTensor<uint8_t> view_451 = x_flat_mx8[(t3 * 544)];
                        gm_to_ub_pad(view_450, view_451, 1, 544, 0, 0, false, 0, 4);
                    }
                    const int32_t q_base = n_q * 4;
                    const int32_t rem_r = b0_n - q_base;
                    for (int32_t r_rem = 0; r_rem < rem_r; r_rem += 1) {
                        const int32_t dst_r_1 = q_base + r_rem;
                        const int64_t tok_row = (int64_t)(ub_idx.load(b0_off + dst_r_1));
                        const Tensor<uint8_t, Position::UB> view_452 = ub_work.slot[1].as<uint8_t>()[(dst_r_1 * 544)];
                        const GMTensor<uint8_t> view_453 = x_flat_mx8[(tok_row * 544)];
                        gm_to_ub_pad(view_452, view_453, 1, 544, 0, 0, false, 0, 4);
                    }
                    ev_s0_ready.set();
                    const int32_t add_300 = (x_row_base_w0 + sb_row) + b0_off;
                    const Tensor<uint8_t, Position::UB> slot_250 = ub_h_q.get(h_ub_slot_carry);
                    const Tensor<uint8_t, Position::UB> q_view = ub_h_q.get(h_ub_slot_carry);
                    const Tensor<uint8_t, Position::UB> slot_251 = ub_h_sp.get(h_ub_slot_carry);
                    const Tensor<uint8_t, Position::UB> view_454 = ub_h_sp.get(h_ub_slot_carry);
                    const Tensor<uint8_t, Position::UB> s_view = ub_h_sp.get(h_ub_slot_carry);
                    ev_s0_ready.wait();
                    ev_h_valid.wait();
                    ascrip::vf_mx_split_mx8_544(s0_ub.ptr(), q_view.ptr(), s_view.ptr(), (int32_t)(b0_n));
                    ev_s0_valid.set();
                    ev_h_ready.set();
                    ev_h_ready.wait();
                    const GMTensor<uint8_t> view_455 = x_ws[(add_300 * 512)];
                    const Tensor<uint8_t, Position::UB> view_456 = ub_h_q.get(h_ub_slot_carry);
                    ub_to_gm_pad(view_455, view_456, 1, b0_n * 512, 0, 0);
                    const GMTensor<uint8_t> view_457 = x_scale_ws[(add_300 * 16)];
                    const Tensor<uint8_t, Position::UB> view_458 = ub_h_sp.get(h_ub_slot_carry);
                    ub_to_gm_pad(view_457, view_458, 1, b0_n * 16, 0, 0);
                    ev_h_valid.set();
                    h_ub_slot_2_state = h_ub_slot_carry + 1;
                } else {
                    h_ub_slot_2_state = h_ub_slot_carry;
                }
                h_ub_slot_3_state = (int32_t)(h_ub_slot_2_state);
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
        int32_t gu_beat_p1_5_state = 0;
        int32_t h0_ready_7_state = 0;
        int32_t h_ub_slot_11_state = h_ub_slot_4;
        int32_t on_s_cur_2_state = s_lo;
        int32_t on_win_b_7_state = 0;
        int32_t on_win_pos_7_state = 0;
        int32_t on_win_tok_5_state = 0;
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) {
            const int32_t gu_beat_p1_carry = (int32_t)(gu_beat_p1_5_state);
            const int32_t h0_ready_carry = (int32_t)(h0_ready_7_state);
            const int32_t h_ub_slot_carry_1 = (int32_t)(h_ub_slot_11_state);
            const int32_t on_s_cur_carry = (int32_t)(on_s_cur_2_state);
            const int32_t on_win_b_carry = (int32_t)(on_win_b_7_state);
            const int32_t on_win_pos_carry = (int32_t)(on_win_pos_7_state);
            const int32_t on_win_tok_carry = (int32_t)(on_win_tok_5_state);
            const int32_t tid = gid + (tile_i * G);
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3);
            const int32_t add_316 = tile_i + 1;
            const bool s0_active_b = add_316 < n_my_tiles;
            const int32_t local_vm = Min(128, Max(vm_65 - sb_row, 0));
            const int32_t vm_lo_p1 = Min(64, local_vm);
            const int32_t vm_hi_p1 = Max(0, local_vm - 64);
            const int32_t h_row_base_w = ((gid * 2) + (tile_i & 1)) * 2048;
            int32_t local_vm_g_2_state = 0;
            int32_t m0_g_2_state = 0;
            int32_t x_row_base_w_2_state = 0;
            if (s0_active_b) {
                const int32_t tid_g = gid + (add_316 * G);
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
                WAIT_CUBE<PIPE_S>(0);
                if (s0_rows_b) {
                    const GMTensor<int32_t> view_687 = sorted_token_row[(m0_g_2 + sb_row)];
                    gm_to_ub_pad(ub_idx, view_687, 1, local_vm_g_2 * 4, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                }
            }
            int32_t gu_beat_p1_1_state = gu_beat_p1_carry;
            int32_t h_ub_slot_8_state = h_ub_slot_carry_1;
            for (int32_t k8_a_1 = 0; k8_a_1 < 4; k8_a_1 += 1) {
                const int32_t gu_beat_p1_carry_1 = (int32_t)(gu_beat_p1_1_state);
                const int32_t h_ub_slot_carry_2 = (int32_t)(h_ub_slot_8_state);
                const int32_t b_off = k8_a_1 * 32;
                const int32_t b_n = Min(32, Max(0, local_vm_g_2 - b_off));
                ev_s0_valid.wait();
                if (s0_active_b) {
                    if (b_n > 0) {
                        const int32_t n_q_1 = b_n >> 2;
                        for (int32_t q_i_1 = 0; q_i_1 < n_q_1; q_i_1 += 1) {
                            const int32_t dst_r_2 = q_i_1 * 4;
                            const int32_t src_i_1 = b_off + dst_r_2;
                            const int64_t t0_1 = (int64_t)(ub_idx.load(src_i_1));
                            const int64_t t1_1 = (int64_t)(ub_idx.load(src_i_1 + 1));
                            const int64_t t2_1 = (int64_t)(ub_idx.load(src_i_1 + 2));
                            const int64_t t3_1 = (int64_t)(ub_idx.load(src_i_1 + 3));
                            const Tensor<uint8_t, Position::UB> view_688 =
                                ub_work.slot[1].as<uint8_t>()[(dst_r_2 * 544)];
                            const GMTensor<uint8_t> view_689 = x_flat_mx8[(t0_1 * 544)];
                            gm_to_ub_pad(view_688, view_689, 1, 544, 0, 0, false, 0, 4);
                            const Tensor<uint8_t, Position::UB> view_690 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 1) * 544)];
                            const GMTensor<uint8_t> view_691 = x_flat_mx8[(t1_1 * 544)];
                            gm_to_ub_pad(view_690, view_691, 1, 544, 0, 0, false, 0, 4);
                            const Tensor<uint8_t, Position::UB> view_692 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 2) * 544)];
                            const GMTensor<uint8_t> view_693 = x_flat_mx8[(t2_1 * 544)];
                            gm_to_ub_pad(view_692, view_693, 1, 544, 0, 0, false, 0, 4);
                            const Tensor<uint8_t, Position::UB> view_694 =
                                ub_work.slot[1].as<uint8_t>()[((dst_r_2 + 3) * 544)];
                            const GMTensor<uint8_t> view_695 = x_flat_mx8[(t3_1 * 544)];
                            gm_to_ub_pad(view_694, view_695, 1, 544, 0, 0, false, 0, 4);
                        }
                        const int32_t q_base_1 = n_q_1 * 4;
                        const int32_t rem_r_1 = b_n - q_base_1;
                        for (int32_t r_rem_1 = 0; r_rem_1 < rem_r_1; r_rem_1 += 1) {
                            const int32_t dst_r_3 = q_base_1 + r_rem_1;
                            const int64_t tok_row_1 = (int64_t)(ub_idx.load(b_off + dst_r_3));
                            const Tensor<uint8_t, Position::UB> view_696 =
                                ub_work.slot[1].as<uint8_t>()[(dst_r_3 * 544)];
                            const GMTensor<uint8_t> view_697 = x_flat_mx8[(tok_row_1 * 544)];
                            gm_to_ub_pad(view_696, view_697, 1, 544, 0, 0, false, 0, 4);
                        }
                    }
                }
                ev_s0_ready.set();
                const int32_t h_dst_a = (h_row_base_w + (k8_a_1 * 256)) + sb_row;
                WAIT_CUBE<PIPE_S>(1);
                for (int32_t half_r = 0; half_r < 2; half_r += 1) {
                    ev_h_valid.wait();
                    const bool cmp_266 = half_r != 0;
                    int32_t vm_h_state = 0;
                    if (cmp_266) {
                        vm_h_state = vm_hi_p1;
                    } else {
                        vm_h_state = vm_lo_p1;
                    }
                    const int32_t vm_h = (int32_t)(vm_h_state);
                    if (vm_h > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_554 = ub_cv_g.get(gu_beat_p1_carry_1);
                        const Tensor<bfloat16_t, Position::UB> slot_555 = ub_cv_u.get(gu_beat_p1_carry_1);
                        const Tensor<uint8_t, Position::UB> slot_556 = ub_h_q.get((h_ub_slot_carry_2 + half_r));
                        const Tensor<uint8_t, Position::UB> slot_557 = ub_h_s.slot[(half_r * 2)];
                        const Tensor<float, Position::UB> view_698 = ub_cv_g.get(gu_beat_p1_carry_1).as<float>();
                        const Tensor<float, Position::UB> g_f32 = ub_cv_g.get(gu_beat_p1_carry_1).as<float>();
                        const Tensor<float, Position::UB> view_699 = ub_cv_u.get(gu_beat_p1_carry_1).as<float>();
                        const Tensor<float, Position::UB> u_f32 = ub_cv_u.get(gu_beat_p1_carry_1).as<float>();
                        const Tensor<uint16_t, Position::UB> view_700 =
                            ub_h_q.get((h_ub_slot_carry_2 + half_r)).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_24 =
                            ub_h_q.get((h_ub_slot_carry_2 + half_r)).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_2(slot_554.ptr(), slot_555.ptr(), g_f32.ptr(),
                            u_f32.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_24.ptr(), slot_557.ptr(),
                            (int32_t)(half_r * 64), (int32_t)(half_r * 64), (int32_t)(gu_beat_p1_carry_1 & 1),
                            (int32_t)(vm_h));
                    }
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_12 = gu_beat_p1_carry_1 + 1;
                WAIT_CUBE<PIPE_S>(1);
                for (int32_t half_r_1 = 0; half_r_1 < 2; half_r_1 += 1) {
                    const bool cmp_268 = half_r_1 != 0;
                    int32_t vm_h_1_state = 0;
                    if (cmp_268) {
                        vm_h_1_state = vm_hi_p1;
                    } else {
                        vm_h_1_state = vm_lo_p1;
                    }
                    const int32_t vm_h_1 = (int32_t)(vm_h_1_state);
                    if (vm_h_1 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_558 = ub_cv_g.get(gu_b_12);
                        const Tensor<bfloat16_t, Position::UB> slot_559 = ub_cv_u.get(gu_b_12);
                        const int32_t add_499 = h_ub_slot_carry_2 + half_r_1;
                        const Tensor<uint8_t, Position::UB> slot_560 = ub_h_q.get(add_499);
                        const int32_t mul_187 = half_r_1 * 2;
                        const Tensor<uint8_t, Position::UB> slot_561 = ub_h_s.slot[mul_187];
                        const Tensor<uint8_t, Position::UB> slot_562 = ub_h_s.slot[(mul_187 + 1)];
                        const Tensor<uint8_t, Position::UB> slot_563 = ub_h_sp.get(add_499);
                        const Tensor<float, Position::UB> view_701 = ub_cv_g.get(gu_b_12).as<float>();
                        const Tensor<float, Position::UB> g_f32_1 = ub_cv_g.get(gu_b_12).as<float>();
                        const Tensor<float, Position::UB> view_702 = ub_cv_u.get(gu_b_12).as<float>();
                        const Tensor<float, Position::UB> u_f32_1 = ub_cv_u.get(gu_b_12).as<float>();
                        const Tensor<uint16_t, Position::UB> view_703 = ub_h_q.get(add_499).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_25 = ub_h_q.get(add_499).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_2(slot_558.ptr(), slot_559.ptr(), g_f32_1.ptr(),
                            u_f32_1.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_25.ptr(), slot_562.ptr(),
                            (int32_t)(half_r_1 * 64), (int32_t)(half_r_1 * 64), (int32_t)(gu_b_12 & 1),
                            (int32_t)(vm_h_1));
                        const Tensor<uint32_t, Position::UB> view_704 = ub_h_s.slot[mul_187].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_705 = ub_h_s.slot[mul_187].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_706 = ub_h_s.slot[(mul_187 + 1)].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_707 = ub_h_s.slot[(mul_187 + 1)].as<uint32_t>();
                        const Tensor<uint8_t, Position::UB> view_708 = ub_h_sp.get(add_499);
                        const Tensor<uint32_t, Position::UB> view_709 = ub_h_sp.get(add_499).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_710 = ub_h_sp.get(add_499).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(view_705.ptr(), view_707.ptr(), view_710.ptr(), (int32_t)(vm_h_1));
                    }
                    ev_h_ready.set();
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_b_13 = gu_b_12 + 1;
                for (int32_t half_r_2 = 0; half_r_2 < 2; half_r_2 += 1) {
                    ev_h_ready.wait();
                    const bool cmp_270 = half_r_2 != 0;
                    int32_t vm_h_2_state = 0;
                    if (cmp_270) {
                        vm_h_2_state = vm_hi_p1;
                    } else {
                        vm_h_2_state = vm_lo_p1;
                    }
                    const int32_t vm_h_2 = (int32_t)(vm_h_2_state);
                    if (vm_h_2 > 0) {
                        const int32_t add_502 = h_ub_slot_carry_2 + half_r_2;
                        const Tensor<uint8_t, Position::UB> slot_564 = ub_h_q.get(add_502);
                        const Tensor<uint8_t, Position::UB> slot_565 = ub_h_sp.get(add_502);
                        const int32_t add_504 = h_dst_a + (half_r_2 * 64);
                        const GMTensor<uint8_t> view_711 = h_ws[(add_504 * 256)];
                        const Tensor<uint8_t, Position::UB> view_712 = ub_h_q.get(add_502);
                        ub_to_gm_pad(view_711, view_712, 1, vm_h_2 * 256, 0, 0);
                        const GMTensor<uint8_t> view_713 = h_scale_ws[(add_504 * 8)];
                        const Tensor<uint8_t, Position::UB> view_714 = ub_h_sp.get(add_502);
                        const Tensor<uint8_t, Position::UB> view_715 = ub_h_sp.get(add_502);
                        const Tensor<uint8_t, Position::UB> view_716 = ub_h_sp.get(add_502);
                        ub_to_gm_pad(view_713, view_716, 1, vm_h_2 * 8, 0, 0);
                    }
                    ev_h_valid.set();
                }
                const int32_t add_507 = h_ub_slot_carry_2 + 2;
                ev_s0_ready.wait();
                int32_t h_ub_slot_7_state = 0;
                if (s0_active_b) {
                    const bool cmp_272 = b_n > 0;
                    int32_t h_ub_slot_6_state = 0;
                    if (cmp_272) {
                        const int32_t add_509 = (x_row_base_w_2 + sb_row) + b_off;
                        const Tensor<uint8_t, Position::UB> slot_566 = ub_h_q.get(add_507);
                        const Tensor<uint8_t, Position::UB> q_view_1 = ub_h_q.get(add_507);
                        const Tensor<uint8_t, Position::UB> slot_567 = ub_h_sp.get(add_507);
                        const Tensor<uint8_t, Position::UB> view_717 = ub_h_sp.get(add_507);
                        const Tensor<uint8_t, Position::UB> s_view_1 = ub_h_sp.get(add_507);
                        ev_h_valid.wait();
                        ascrip::vf_mx_split_mx8_544_1(s0_ub.ptr(), q_view_1.ptr(), s_view_1.ptr(), (int32_t)(b_n));
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<uint8_t> view_718 = x_ws[(add_509 * 512)];
                        const Tensor<uint8_t, Position::UB> view_719 = ub_h_q.get(add_507);
                        ub_to_gm_pad(view_718, view_719, 1, b_n * 512, 0, 0);
                        const GMTensor<uint8_t> view_720 = x_scale_ws[(add_509 * 16)];
                        const Tensor<uint8_t, Position::UB> view_721 = ub_h_sp.get(add_507);
                        ub_to_gm_pad(view_720, view_721, 1, b_n * 16, 0, 0);
                        ev_h_valid.set();
                        h_ub_slot_6_state = add_507 + 1;
                    } else {
                        h_ub_slot_6_state = add_507;
                    }
                    h_ub_slot_7_state = (int32_t)(h_ub_slot_6_state);
                } else {
                    h_ub_slot_7_state = add_507;
                }
                const int32_t h_ub_slot_7 = (int32_t)(h_ub_slot_7_state);
                ev_s0_valid.set();
                gu_beat_p1_1_state = gu_b_13;
                h_ub_slot_8_state = h_ub_slot_7;
            }
            const int32_t gu_beat_p1_1 = (int32_t)(gu_beat_p1_1_state);
            const int32_t h_ub_slot_8 = (int32_t)(h_ub_slot_8_state);
            if (s0_active_b) {
                if (s0_rows_b) {
                    ev_idx_s2m2.set();
                    ev_idx_s2m2.wait();
                }
                VEC_READY<PIPE_MTE3>(0);
            }
            VEC_READY<PIPE_MTE3>(2);
            WAIT_CUBE<PIPE_S>(2);
            const bool cmp_273 = my_tokens > 0;
            int32_t h0_ready_6_state = 0;
            if (cmp_273) {
                const bool cmp_274 = enable_online_h0_4 != 0;
                int32_t h0_ready_5_state = 0;
                if (cmp_274) {
                    const bool cmp_275 = h0_ready_carry == 0;
                    int32_t h0_ready_4_state = 0;
                    if (cmp_275) {
                        const bool cmp_276 = tile_i > h0_my_tiles;
                        int32_t h0_ready_3_state = 0;
                        if (cmp_276) {
                            ev_r_s2v.set();
                            ev_r_s2v.wait();
                            simt::launch<ascrip::simt_mx_poll_head0_done>(64, head0_done_ws.ptr(), ub_idx.ptr());
                            ev_r_v2s.set();
                            ev_r_v2s.wait();
                            const bool cmp_277 = ub_idx.load(0) >= G;
                            int32_t h0_ready_2_state = 0;
                            if (cmp_277) {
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
            int32_t gu_beat_p1_4_state = gu_beat_p1_1;
            int32_t h_ub_slot_10_state = h_ub_slot_8;
            int32_t on_s_cur_1_state = on_s_cur_carry;
            int32_t on_win_b_6_state = on_win_b_carry;
            int32_t on_win_pos_6_state = on_win_pos_carry;
            int32_t on_win_tok_4_state = on_win_tok_carry;
            for (int32_t k8_b_1 = 4; k8_b_1 < 8; k8_b_1 += 1) {
                const int32_t gu_beat_p1_carry_2 = (int32_t)(gu_beat_p1_4_state);
                const int32_t h_ub_slot_carry_3 = (int32_t)(h_ub_slot_10_state);
                const int32_t on_s_cur_carry_1 = (int32_t)(on_s_cur_1_state);
                const int32_t on_win_b_carry_1 = (int32_t)(on_win_b_6_state);
                const int32_t on_win_pos_carry_1 = (int32_t)(on_win_pos_6_state);
                const int32_t on_win_tok_carry_1 = (int32_t)(on_win_tok_4_state);
                const int32_t h_dst_b = (h_row_base_w + (k8_b_1 * 256)) + sb_row;
                const bool cmp_278 = h0_ready_6 != 0;
                int32_t on_win_b_4_state = 0;
                int32_t on_win_pos_4_state = 0;
                int32_t on_win_tok_3_state = 0;
                if (cmp_278) {
                    const bool cmp_279 = on_s_cur_carry_1 < s_hi;
                    int32_t on_win_b_3_state = 0;
                    int32_t on_win_pos_3_state = 0;
                    int32_t on_win_tok_2_state = 0;
                    if (cmp_279) {
                        const bool cmp_280 = on_win_pos_carry_1 >= on_win_tok_carry_1;
                        int32_t on_win_b_2_state = 0;
                        int32_t on_win_pos_2_state = 0;
                        int32_t on_win_tok_1_state = 0;
                        if (cmp_280) {
                            if (on_win_tok_carry_1 > 0) {
                                ev_idx_s2m2.set();
                                ev_idx_s2m2.wait();
                                ev_pwin_v2m2.set();
                                ev_pwin_v2m2.wait();
                            }
                            const int32_t w_on_tok = Min(96, s_hi - on_s_cur_carry_1);
                            const int32_t w_on_meta = w_on_tok * 8;
                            const int32_t mul_197 = on_s_cur_carry_1 * 8;
                            const int32_t add_513 = mul_197 + w_on_meta;
                            const GMTensor<int32_t> view_722 = row_to_sorted_pos[mul_197];
                            const int32_t mul_289 = w_on_meta * 4;
                            gm_to_ub_pad(r2s_on_ub, view_722, 1, mul_289, 0, 0);
                            const GMTensor<float> view_723 = topk_probs[mul_197];
                            gm_to_ub_pad(prob_on_ub, view_723, 1, mul_289, 0, 0);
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
                if (cmp_278) {
                    on_rem_2_state = Max(0, on_win_tok_3 - on_win_pos_4);
                } else {
                    on_rem_2_state = 0;
                }
                const int32_t on_rem_2 = (int32_t)(on_rem_2_state);
                const int32_t on_c_a = Min(3, on_rem_2);
                const int32_t on_c_b = Min(3, Max(0, on_rem_2 - 3));
                const int32_t on_c_tot = Min(12, on_rem_2);
                ev_s0_valid.wait();
                if (on_c_a > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_568 = ub_work.slot[1];
                    const int32_t mul_201 = on_win_pos_4 * 8;
                    for (int32_t t_i = 0; t_i < on_c_a; t_i += 1) {
                        const int32_t mul_202 = t_i * 8;
                        const int32_t mb = mul_201 + mul_202;
                        for (int32_t k_i = 0; k_i < 8; k_i += 1) {
                            const int32_t add_515 = mb + k_i;
                            const Tensor<int32_t, Position::UB> point_34 = ub_work.slot[0].as<int32_t>()[add_515];
                            const int64_t pos_k = (int64_t)(point_34.load(0));
                            if (pos_k >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_724 =
                                    ub_work.slot[1][((mul_202 + k_i) * 512)];
                                const GMTensor<bfloat16_t> view_725 = sorted_output[(pos_k * 512)];
                                gm_to_ub_pad(view_724, view_725, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                for (int32_t half_r_3 = 0; half_r_3 < 2; half_r_3 += 1) {
                    ev_h_valid.wait();
                    const bool cmp_285 = half_r_3 != 0;
                    int32_t vm_h_3_state = 0;
                    if (cmp_285) {
                        vm_h_3_state = vm_hi_p1;
                    } else {
                        vm_h_3_state = vm_lo_p1;
                    }
                    const int32_t vm_h_3 = (int32_t)(vm_h_3_state);
                    if (vm_h_3 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_569 = ub_cv_g.get(gu_beat_p1_carry_2);
                        const Tensor<bfloat16_t, Position::UB> slot_570 = ub_cv_u.get(gu_beat_p1_carry_2);
                        const Tensor<uint8_t, Position::UB> slot_571 = ub_h_q.get((h_ub_slot_carry_3 + half_r_3));
                        const Tensor<uint8_t, Position::UB> slot_572 = ub_h_s.slot[(half_r_3 * 2)];
                        const Tensor<float, Position::UB> view_726 = ub_cv_g.get(gu_beat_p1_carry_2).as<float>();
                        const Tensor<float, Position::UB> g_f32_2 = ub_cv_g.get(gu_beat_p1_carry_2).as<float>();
                        const Tensor<float, Position::UB> view_727 = ub_cv_u.get(gu_beat_p1_carry_2).as<float>();
                        const Tensor<float, Position::UB> u_f32_2 = ub_cv_u.get(gu_beat_p1_carry_2).as<float>();
                        const Tensor<uint16_t, Position::UB> view_728 =
                            ub_h_q.get((h_ub_slot_carry_3 + half_r_3)).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_26 =
                            ub_h_q.get((h_ub_slot_carry_3 + half_r_3)).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_2(slot_569.ptr(), slot_570.ptr(), g_f32_2.ptr(),
                            u_f32_2.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_26.ptr(), slot_572.ptr(),
                            (int32_t)(half_r_3 * 64), (int32_t)(half_r_3 * 64), (int32_t)(gu_beat_p1_carry_2 & 1),
                            (int32_t)(vm_h_3));
                    }
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_beat_p1_2 = gu_beat_p1_carry_2 + 1;
                ev_s0_ready.wait();
                if (on_c_a > 0) {
                    const int64_t on_s_a64 = (int64_t)(on_s_cur_carry_1);
                    const int64_t on_c_a64 = (int64_t)(on_c_a);
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_573 = ub_work.slot[1];
                    const Tensor<float, Position::UB> view_729 = ub_work.slot[0].as<float>()[(768 + (on_win_b_4 * 24))];
                    const Tensor<int32_t, Position::UB> view_730 = ub_work.slot[0].as<int32_t>()[(on_win_b_4 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_573.ptr(), view_729.ptr(), view_730.ptr(), out_on_ub.ptr(), (int32_t)(on_c_a));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_731 = out_routed[(on_s_a64 * H_dhead)];
                    const int32_t sub_401 = H + -1;
                    ub_to_gm_pad(view_731, out_on_ub, on_c_a, 1024, 0, (sub_401 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                ev_s0_valid.wait();
                if (on_c_b > 0) {
                    const Tensor<bfloat16_t, Position::UB> slot_574 = ub_work.slot[1];
                    const int32_t mul_206 = (on_win_pos_4 + 3) * 8;
                    for (int32_t t_i_1 = 0; t_i_1 < on_c_b; t_i_1 += 1) {
                        const int32_t mul_207 = t_i_1 * 8;
                        const int32_t mb_1 = mul_206 + mul_207;
                        for (int32_t k_i_1 = 0; k_i_1 < 8; k_i_1 += 1) {
                            const int32_t add_523 = mb_1 + k_i_1;
                            const Tensor<int32_t, Position::UB> point_35 = ub_work.slot[0].as<int32_t>()[add_523];
                            const int64_t pos_k_1 = (int64_t)(point_35.load(0));
                            if (pos_k_1 >= 0LL) {
                                const Tensor<bfloat16_t, Position::UB> view_732 =
                                    ub_work.slot[1][((mul_207 + k_i_1) * 512)];
                                const GMTensor<bfloat16_t> view_733 = sorted_output[(pos_k_1 * 512)];
                                gm_to_ub_pad(view_732, view_733, 1, 1024, 0, 0, false, 0, 4);
                            }
                        }
                    }
                }
                ev_s0_ready.set();
                WAIT_CUBE<PIPE_S>(1);
                for (int32_t half_r_4 = 0; half_r_4 < 2; half_r_4 += 1) {
                    const bool cmp_290 = half_r_4 != 0;
                    int32_t vm_h_4_state = 0;
                    if (cmp_290) {
                        vm_h_4_state = vm_hi_p1;
                    } else {
                        vm_h_4_state = vm_lo_p1;
                    }
                    const int32_t vm_h_4 = (int32_t)(vm_h_4_state);
                    if (vm_h_4 > 0) {
                        const Tensor<bfloat16_t, Position::UB> slot_575 = ub_cv_g.get(gu_beat_p1_2);
                        const Tensor<bfloat16_t, Position::UB> slot_576 = ub_cv_u.get(gu_beat_p1_2);
                        const int32_t add_528 = h_ub_slot_carry_3 + half_r_4;
                        const Tensor<uint8_t, Position::UB> slot_577 = ub_h_q.get(add_528);
                        const int32_t mul_208 = half_r_4 * 2;
                        const Tensor<uint8_t, Position::UB> slot_578 = ub_h_s.slot[mul_208];
                        const Tensor<uint8_t, Position::UB> slot_579 = ub_h_s.slot[(mul_208 + 1)];
                        const Tensor<uint8_t, Position::UB> slot_580 = ub_h_sp.get(add_528);
                        const Tensor<float, Position::UB> view_734 = ub_cv_g.get(gu_beat_p1_2).as<float>();
                        const Tensor<float, Position::UB> g_f32_3 = ub_cv_g.get(gu_beat_p1_2).as<float>();
                        const Tensor<float, Position::UB> view_735 = ub_cv_u.get(gu_beat_p1_2).as<float>();
                        const Tensor<float, Position::UB> u_f32_3 = ub_cv_u.get(gu_beat_p1_2).as<float>();
                        const Tensor<uint16_t, Position::UB> view_736 = ub_h_q.get(add_528).as<uint16_t>();
                        const Tensor<uint16_t, Position::UB> out_q_u16_27 = ub_h_q.get(add_528).as<uint16_t>();
                        ascrip::vf_mx_swiglu7_mxfp8_64_pair_half_2(slot_575.ptr(), slot_576.ptr(), g_f32_3.ptr(),
                            u_f32_3.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_27.ptr(), slot_579.ptr(),
                            (int32_t)(half_r_4 * 64), (int32_t)(half_r_4 * 64), (int32_t)(gu_beat_p1_2 & 1),
                            (int32_t)(vm_h_4));
                        const Tensor<uint32_t, Position::UB> view_737 = ub_h_s.slot[mul_208].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_738 = ub_h_s.slot[mul_208].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_739 = ub_h_s.slot[(mul_208 + 1)].as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_740 = ub_h_s.slot[(mul_208 + 1)].as<uint32_t>();
                        const Tensor<uint8_t, Position::UB> view_741 = ub_h_sp.get(add_528);
                        const Tensor<uint32_t, Position::UB> view_742 = ub_h_sp.get(add_528).as<uint32_t>();
                        const Tensor<uint32_t, Position::UB> view_743 = ub_h_sp.get(add_528).as<uint32_t>();
                        ascrip::vf_mx_zip_s4_to_s8(view_738.ptr(), view_740.ptr(), view_743.ptr(), (int32_t)(vm_h_4));
                    }
                    ev_h_ready.set();
                }
                VEC_READY<PIPE_V>(1);
                const int32_t gu_beat_p1_3 = gu_beat_p1_2 + 1;
                for (int32_t half_r_5 = 0; half_r_5 < 2; half_r_5 += 1) {
                    ev_h_ready.wait();
                    const bool cmp_292 = half_r_5 != 0;
                    int32_t vm_h_5_state = 0;
                    if (cmp_292) {
                        vm_h_5_state = vm_hi_p1;
                    } else {
                        vm_h_5_state = vm_lo_p1;
                    }
                    const int32_t vm_h_5 = (int32_t)(vm_h_5_state);
                    if (vm_h_5 > 0) {
                        const int32_t add_531 = h_ub_slot_carry_3 + half_r_5;
                        const Tensor<uint8_t, Position::UB> slot_581 = ub_h_q.get(add_531);
                        const Tensor<uint8_t, Position::UB> slot_582 = ub_h_sp.get(add_531);
                        const int32_t add_533 = h_dst_b + (half_r_5 * 64);
                        const GMTensor<uint8_t> view_744 = h_ws[(add_533 * 256)];
                        const Tensor<uint8_t, Position::UB> view_745 = ub_h_q.get(add_531);
                        ub_to_gm_pad(view_744, view_745, 1, vm_h_5 * 256, 0, 0);
                        const GMTensor<uint8_t> view_746 = h_scale_ws[(add_533 * 8)];
                        const Tensor<uint8_t, Position::UB> view_747 = ub_h_sp.get(add_531);
                        const Tensor<uint8_t, Position::UB> view_748 = ub_h_sp.get(add_531);
                        const Tensor<uint8_t, Position::UB> view_749 = ub_h_sp.get(add_531);
                        ub_to_gm_pad(view_746, view_749, 1, vm_h_5 * 8, 0, 0);
                    }
                    ev_h_valid.set();
                }
                const int32_t h_ub_slot_9 = h_ub_slot_carry_3 + 2;
                ev_s0_ready.wait();
                if (on_c_b > 0) {
                    const int64_t on_s_b64 = (int64_t)(on_s_cur_carry_1 + 3);
                    const int64_t on_c_b64 = (int64_t)(on_c_b);
                    ev_hs_valid.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_583 = ub_work.slot[1];
                    const int32_t and_16 = (on_win_b_4 + 1) & 31;
                    const Tensor<float, Position::UB> view_750 = ub_work.slot[0].as<float>()[(768 + (and_16 * 24))];
                    const Tensor<int32_t, Position::UB> view_751 = ub_work.slot[0].as<int32_t>()[(and_16 * 24)];
                    ascrip::vf_mx_unpermute_3x8_512(
                        slot_583.ptr(), view_750.ptr(), view_751.ptr(), out_on_ub.ptr(), (int32_t)(on_c_b));
                    ev_hs_ready.set();
                    ev_hs_ready.wait();
                    const GMTensor<bfloat16_t> view_752 = out_routed[(on_s_b64 * H_dhead)];
                    const int32_t sub_407 = H + -1;
                    ub_to_gm_pad(view_752, out_on_ub, on_c_b, 1024, 0, (sub_407 * 512) * 2, 4);
                    ev_hs_valid.set();
                }
                ev_s0_valid.set();
                for (int32_t cd_i = 0; cd_i < 2; cd_i += 1) {
                    const int32_t mul_215 = (cd_i + 2) * 3;
                    const int32_t on_c_cd = Min(3, Max(0, on_rem_2 - mul_215));
                    if (on_c_cd > 0) {
                        const int64_t on_s_cd64 = (int64_t)(on_s_cur_carry_1 + mul_215);
                        const int64_t on_c_cd64 = (int64_t)(on_c_cd);
                        ev_s0_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_584 = ub_work.slot[1];
                        const int32_t mul_218 = (on_win_pos_4 + mul_215) * 8;
                        for (int32_t t_i_2 = 0; t_i_2 < on_c_cd; t_i_2 += 1) {
                            const int32_t mul_219 = t_i_2 * 8;
                            const int32_t mb_2 = mul_218 + mul_219;
                            for (int32_t k_i_2 = 0; k_i_2 < 8; k_i_2 += 1) {
                                const int32_t add_545 = mb_2 + k_i_2;
                                const Tensor<int32_t, Position::UB> point_36 = ub_work.slot[0].as<int32_t>()[add_545];
                                const int64_t pos_k_2 = (int64_t)(point_36.load(0));
                                if (pos_k_2 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_753 =
                                        ub_work.slot[1][((mul_219 + k_i_2) * 512)];
                                    const GMTensor<bfloat16_t> view_754 = sorted_output[(pos_k_2 * 512)];
                                    gm_to_ub_pad(view_753, view_754, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_s0_ready.set();
                        ev_s0_ready.wait();
                        ev_hs_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_585 = ub_work.slot[1];
                        const int32_t and_18 = ((on_win_b_4 + 2) + cd_i) & 31;
                        const Tensor<float, Position::UB> view_755 = ub_work.slot[0].as<float>()[(768 + (and_18 * 24))];
                        const Tensor<int32_t, Position::UB> view_756 = ub_work.slot[0].as<int32_t>()[(and_18 * 24)];
                        ascrip::vf_mx_unpermute_3x8_512(
                            slot_585.ptr(), view_755.ptr(), view_756.ptr(), out_on_ub.ptr(), (int32_t)(on_c_cd));
                        ev_hs_ready.set();
                        ev_hs_ready.wait();
                        const GMTensor<bfloat16_t> view_757 = out_routed[(on_s_cd64 * H_dhead)];
                        const int32_t sub_412 = H + -1;
                        ub_to_gm_pad(view_757, out_on_ub, on_c_cd, 1024, 0, (sub_412 * 512) * 2, 4);
                        ev_hs_valid.set();
                        ev_s0_valid.set();
                    }
                }
                const int32_t on_s_cur = on_s_cur_carry_1 + on_c_tot;
                const int32_t on_win_pos_5 = on_win_pos_4 + on_c_tot;
                const int32_t on_win_b_5 = (on_win_b_4 + 4) & 31;
                gu_beat_p1_4_state = gu_beat_p1_3;
                h_ub_slot_10_state = h_ub_slot_9;
                on_s_cur_1_state = on_s_cur;
                on_win_b_6_state = on_win_b_5;
                on_win_pos_6_state = on_win_pos_5;
                on_win_tok_4_state = on_win_tok_3;
            }
            const int32_t gu_beat_p1_4 = (int32_t)(gu_beat_p1_4_state);
            const int32_t h_ub_slot_10 = (int32_t)(h_ub_slot_10_state);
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
            gu_beat_p1_5_state = gu_beat_p1_4;
            h0_ready_7_state = h0_ready_6;
            h_ub_slot_11_state = h_ub_slot_10;
            on_s_cur_2_state = on_s_cur_1;
            on_win_b_7_state = on_win_b_6;
            on_win_pos_7_state = on_win_pos_6;
            on_win_tok_5_state = on_win_tok_4;
        }
        const int32_t h0_ready_7 = (int32_t)(h0_ready_7_state);
        const int32_t h_ub_slot_11 = (int32_t)(h_ub_slot_11_state);
        const int32_t on_s_cur_2 = (int32_t)(on_s_cur_2_state);
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G);
        const int32_t load_18 = tile_sched.load(tid_l * 4);
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2);
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3);
        h0_ready_8_state = h0_ready_7;
        h_ub_slot_12_state = h_ub_slot_11;
        on_s_cur_3_state = on_s_cur_2;
    } else {
        h0_ready_8_state = 0;
        h_ub_slot_12_state = 0;
        on_s_cur_3_state = s_lo;
    }
    const int32_t h0_ready_8 = (int32_t)(h0_ready_8_state);
    const int32_t h_ub_slot_12 = (int32_t)(h_ub_slot_12_state);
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
        const int32_t idiv_325 = vid / H;
        const int32_t idiv_326 = vid % H;
        const bool idiv_327 = idiv_326 != 0;
        const bool idiv_328 = vid < 0;
        const bool idiv_330 = idiv_328 != false;
        const bool idiv_331 = idiv_327 && idiv_330;
        const int32_t idiv_332 = (idiv_331) ? (1) : (0);
        const int32_t div = idiv_325 - idiv_332;
        const int32_t h_ep_start = vid - (div * H);
        int32_t gu_ub_slot_2_state = 0;
        int32_t h_ub_slot_14_state = h_ub_slot_12;
        for (int32_t h_i = 0; h_i < H; h_i += 1) {
            const int32_t gu_ub_slot_carry = (int32_t)(gu_ub_slot_2_state);
            const int32_t h_ub_slot_carry_4 = (int32_t)(h_ub_slot_14_state);
            const int32_t h_off_raw = h_i + h_ep_start;
            const bool cmp_391 = h_off_raw >= H;
            int32_t h_off_1_state = 0;
            if (cmp_391) {
                h_off_1_state = h_off_raw - H;
            } else {
                h_off_1_state = h_off_raw;
            }
            const int32_t h_off_1 = (int32_t)(h_off_1_state);
            const bool cmp_392 = h_off_1 == 0;
            int32_t s_ep_start_state = 0;
            if (cmp_392) {
                s_ep_start_state = on_s_cur_3;
            } else {
                s_ep_start_state = s_lo;
            }
            const int32_t s_ep_start = (int32_t)(s_ep_start_state);
            const bool cmp_393 = s_ep_start < s_hi;
            int32_t gu_ub_slot_1_state = 0;
            int32_t h_ub_slot_13_state = 0;
            if (cmp_393) {
                const int32_t h_col_off = h_off_1 * 512;
                const int32_t max_20 = Max(0, s_hi - s_ep_start);
                const int32_t idiv_333 = max_20 / 768;
                const int32_t idiv_334 = max_20 % 768;
                const bool idiv_335 = idiv_334 != 0;
                const bool idiv_336 = max_20 < 0;
                const bool idiv_338 = idiv_336 == false;
                const bool idiv_339 = idiv_335 && idiv_338;
                const int32_t idiv_340 = (idiv_339) ? (1) : (0);
                const int32_t n_ep_wins = idiv_333 + idiv_340;
                int32_t gu_s_6_state = gu_ub_slot_carry;
                int32_t h_s_15_state = h_ub_slot_carry_4;
                for (int32_t w_ep = 0; w_ep < n_ep_wins; w_ep += 1) {
                    const int32_t gu_s_carry = (int32_t)(gu_s_6_state);
                    const int32_t h_s_carry = (int32_t)(h_s_15_state);
                    const int32_t w_s0 = s_ep_start + (w_ep * 768);
                    const int32_t w_tok = Min(768, s_hi - w_s0);
                    const int32_t w_meta = w_tok * 8;
                    const int32_t mul_254 = w_s0 * 8;
                    const int32_t add_829 = mul_254 + w_meta;
                    const GMTensor<int32_t> view_1086 = row_to_sorted_pos[((h_off_1 * S_pad_topk) + mul_254)];
                    const int32_t mul_294 = w_meta * 4;
                    gm_to_ub_pad(r2s_ep_ub, view_1086, 1, mul_294, 0, 0);
                    const GMTensor<float> view_1087 = topk_probs[((h_off_1 * S_topk) + mul_254)];
                    gm_to_ub_pad(prob_ep_ub, view_1087, 1, mul_294, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                    const int32_t idiv_341 = w_tok / 3;
                    const int32_t idiv_342 = w_tok % 3;
                    const bool idiv_343 = idiv_342 != 0;
                    const bool idiv_344 = w_tok < 0;
                    const bool idiv_346 = idiv_344 != false;
                    const bool idiv_347 = idiv_343 && idiv_346;
                    const int32_t idiv_348 = (idiv_347) ? (1) : (0);
                    const int32_t n_full_w = idiv_341 - idiv_348;
                    const int32_t u_chunk_dyn = Min(3, w_tok);
                    const bool cmp_394 = n_full_w > 0;
                    int32_t gu_s_3_state = 0;
                    int32_t h_s_12_state = 0;
                    if (cmp_394) {
                        const Tensor<bfloat16_t, Position::UB> slot_857 = ub_work.slot[(gu_s_carry & 1)];
                        ev_gu_valid.wait();
                        for (int32_t t_i_3 = 0; t_i_3 < 3; t_i_3 += 1) {
                            const int32_t mul_258 = t_i_3 * 8;
                            for (int32_t k_i_3 = 0; k_i_3 < 8; k_i_3 += 1) {
                                const int32_t add_831 = mul_258 + k_i_3;
                                const Tensor<int32_t, Position::UB> point_40 = ub_cv_g.slot[0].as<int32_t>()[add_831];
                                const int64_t pos_k_3 = (int64_t)(point_40.load(0));
                                if (pos_k_3 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_1088 =
                                        ub_work.slot[(gu_s_carry & 1)][((mul_258 + k_i_3) * 512)];
                                    const GMTensor<bfloat16_t> view_1089 = sorted_output[(pos_k_3 * 512)];
                                    gm_to_ub_pad(view_1088, view_1089, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const int32_t sub_575 = n_full_w - 1;
                        int32_t gu_s_1_state = gu_s_carry;
                        int32_t h_s_10_state = h_s_carry;
                        for (int32_t c_i = 0; c_i < sub_575; c_i += 1) {
                            const int32_t gu_s_carry_1 = (int32_t)(gu_s_1_state);
                            const int32_t h_s_carry_1 = (int32_t)(h_s_10_state);
                            const Tensor<bfloat16_t, Position::UB> slot_858 = ub_work.slot[((gu_s_carry_1 + 1) & 1)];
                            const int32_t mul_260 = ((c_i + 1) * 3) * 8;
                            ev_gu_valid.wait();
                            for (int32_t t_i_4 = 0; t_i_4 < 3; t_i_4 += 1) {
                                const int32_t mul_261 = t_i_4 * 8;
                                const int32_t mb_4 = mul_260 + mul_261;
                                for (int32_t k_i_4 = 0; k_i_4 < 8; k_i_4 += 1) {
                                    const int32_t add_838 = mb_4 + k_i_4;
                                    const Tensor<int32_t, Position::UB> point_41 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_838];
                                    const int64_t pos_k_4 = (int64_t)(point_41.load(0));
                                    if (pos_k_4 >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_1090 =
                                            ub_work.slot[((gu_s_carry_1 + 1) & 1)][((mul_261 + k_i_4) * 512)];
                                        const GMTensor<bfloat16_t> view_1091 = sorted_output[(pos_k_4 * 512)];
                                        gm_to_ub_pad(view_1090, view_1091, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const int32_t c_cl = c_i & 255;
                            const Tensor<bfloat16_t, Position::UB> slot_859 = ub_work.slot[(gu_s_carry_1 & 1)];
                            const Tensor<float, Position::UB> view_1092 = ub_cv_u.slot[0].as<float>()[(c_cl * 24)];
                            const Tensor<int32_t, Position::UB> view_1093 = ub_cv_g.slot[0].as<int32_t>()[(c_cl * 24)];
                            const int64_t s_cur_64 = (int64_t)(w_s0 + (c_i * 3));
                            const int64_t chunk_64 = (int64_t)(u_chunk_dyn);
                            const Tensor<uint8_t, Position::UB> slot_860 = ub_h_q.slot[(h_s_carry_1 & 1)];
                            const Tensor<uint8_t, Position::UB> view_1094 = ub_h_q.slot[(h_s_carry_1 & 1)];
                            const Tensor<bfloat16_t, Position::UB> view_1095 =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>();
                            const Tensor<bfloat16_t, Position::UB> out_slot =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>();
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_mx_unpermute_3x8_512_1(slot_859.ptr(), view_1092.ptr(), view_1093.ptr(),
                                out_slot.ptr(), (int32_t)(u_chunk_dyn));
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_1096 = out_routed[((s_cur_64 * H_dhead) + h_col_off)];
                            const int32_t sub_580 = H + -1;
                            ub_to_gm_pad(view_1096, out_slot, u_chunk_dyn, 1024, 0, (sub_580 * 512) * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_s_9 = h_s_carry_1 + 1;
                            gu_s_1_state = gu_s_carry_1 + 1;
                            h_s_10_state = h_s_9;
                        }
                        const int32_t gu_s_1 = (int32_t)(gu_s_1_state);
                        const int32_t h_s_10 = (int32_t)(h_s_10_state);
                        const int32_t last_c = n_full_w - 1;
                        const int32_t last_cl = last_c & 255;
                        const Tensor<bfloat16_t, Position::UB> slot_861 = ub_work.slot[(gu_s_1 & 1)];
                        const Tensor<float, Position::UB> view_1097 = ub_cv_u.slot[0].as<float>()[(last_cl * 24)];
                        const Tensor<int32_t, Position::UB> view_1098 = ub_cv_g.slot[0].as<int32_t>()[(last_cl * 24)];
                        const int64_t s_cur_64_1 = (int64_t)(w_s0 + (last_c * 3));
                        const int64_t chunk_64_1 = (int64_t)(u_chunk_dyn);
                        const Tensor<uint8_t, Position::UB> slot_862 = ub_h_q.slot[(h_s_10 & 1)];
                        const Tensor<uint8_t, Position::UB> view_1099 = ub_h_q.slot[(h_s_10 & 1)];
                        const Tensor<bfloat16_t, Position::UB> view_1100 = ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>();
                        const Tensor<bfloat16_t, Position::UB> out_slot_1 = ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>();
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_mx_unpermute_3x8_512_1(
                            slot_861.ptr(), view_1097.ptr(), view_1098.ptr(), out_slot_1.ptr(), (int32_t)(u_chunk_dyn));
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_1101 = out_routed[((s_cur_64_1 * H_dhead) + h_col_off)];
                        const int32_t sub_583 = H + -1;
                        ub_to_gm_pad(view_1101, out_slot_1, u_chunk_dyn, 1024, 0, (sub_583 * 512) * 2, 4);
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
                    const int32_t mul_266 = n_full_w * 3;
                    const int32_t rem_w = w_tok - mul_266;
                    const bool cmp_397 = rem_w > 0;
                    int32_t gu_s_5_state = 0;
                    int32_t h_s_14_state = 0;
                    if (cmp_397) {
                        const int32_t tail_cl = n_full_w & 255;
                        ev_gu_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_863 = ub_work.slot[(gu_s_3 & 1)];
                        const int32_t mul_268 = mul_266 * 8;
                        for (int32_t t_i_5 = 0; t_i_5 < rem_w; t_i_5 += 1) {
                            const int32_t mul_269 = t_i_5 * 8;
                            const int32_t mb_5 = mul_268 + mul_269;
                            for (int32_t k_i_5 = 0; k_i_5 < 8; k_i_5 += 1) {
                                const int32_t add_849 = mb_5 + k_i_5;
                                const Tensor<int32_t, Position::UB> point_42 = ub_cv_g.slot[0].as<int32_t>()[add_849];
                                const int64_t pos_k_5 = (int64_t)(point_42.load(0));
                                if (pos_k_5 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_1102 =
                                        ub_work.slot[(gu_s_3 & 1)][((mul_269 + k_i_5) * 512)];
                                    const GMTensor<bfloat16_t> view_1103 = sorted_output[(pos_k_5 * 512)];
                                    gm_to_ub_pad(view_1102, view_1103, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const Tensor<bfloat16_t, Position::UB> slot_864 = ub_work.slot[(gu_s_3 & 1)];
                        const Tensor<float, Position::UB> view_1104 = ub_cv_u.slot[0].as<float>()[(tail_cl * 24)];
                        const Tensor<int32_t, Position::UB> view_1105 = ub_cv_g.slot[0].as<int32_t>()[(tail_cl * 24)];
                        const int64_t s_cur_64_2 = (int64_t)(w_s0 + (n_full_w * 3));
                        const int64_t chunk_64_2 = (int64_t)(rem_w);
                        const Tensor<uint8_t, Position::UB> slot_865 = ub_h_q.slot[(h_s_12 & 1)];
                        const Tensor<uint8_t, Position::UB> view_1106 = ub_h_q.slot[(h_s_12 & 1)];
                        const Tensor<bfloat16_t, Position::UB> view_1107 = ub_h_q.slot[(h_s_12 & 1)].as<bfloat16_t>();
                        const Tensor<bfloat16_t, Position::UB> out_slot_2 = ub_h_q.slot[(h_s_12 & 1)].as<bfloat16_t>();
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_mx_unpermute_3x8_512_2(
                            slot_864.ptr(), view_1104.ptr(), view_1105.ptr(), out_slot_2.ptr(), (int32_t)(rem_w));
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_1108 = out_routed[((s_cur_64_2 * H_dhead) + h_col_off)];
                        const int32_t sub_588 = H + -1;
                        ub_to_gm_pad(view_1108, out_slot_2, rem_w, 1024, 0, (sub_588 * 512) * 2, 4);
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
                h_ub_slot_13_state = h_s_15;
            } else {
                gu_ub_slot_1_state = gu_ub_slot_carry;
                h_ub_slot_13_state = h_ub_slot_carry_4;
            }
            const int32_t gu_ub_slot_1 = (int32_t)(gu_ub_slot_1_state);
            const int32_t h_ub_slot_13 = (int32_t)(h_ub_slot_13_state);
            gu_ub_slot_2_state = gu_ub_slot_1;
            h_ub_slot_14_state = h_ub_slot_13;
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

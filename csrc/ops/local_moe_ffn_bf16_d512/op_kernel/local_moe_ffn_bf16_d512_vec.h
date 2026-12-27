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

__simt_vf__ __launch_bounds__(256) inline void simt_bf16_route_hist_slice(__gm__ int32_t *topk_indices,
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

__simt_vf__ __launch_bounds__(64) inline void simt_bf16_route_scan1(__gm__ int32_t *local_hist,
    __gm__ int32_t *core_base, __gm__ int32_t *expert_counts, int32_t vid, int32_t V, int32_t H, int32_t E_per_h,
    int32_t Eh_pad, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id();
    const int32_t lane = t & 15;
    const int32_t grp = t >> 4;
    const int32_t idiv_1 = Eh_pad / 16;
    const int32_t idiv_2 = Eh_pad % 16;
    const bool idiv_3 = idiv_2 != 0;
    const bool idiv_4 = Eh_pad < 0;
    const bool idiv_6 = idiv_4 != false;
    const bool idiv_7 = idiv_3 && idiv_6;
    const int32_t idiv_8 = (idiv_7) ? (1) : (0);
    const int32_t n_ec = idiv_1 - idiv_8;
    const int32_t total_ck = H * n_ec;
    const int32_t ck_stride = 4 * V;
    const int32_t add = vid + (grp * V);
    for (int32_t ck = add; ((ck_stride) > 0 ? ck < total_ck : ck > total_ck); ck += ck_stride) {
        const int32_t idiv_9 = ck / n_ec;
        const int32_t idiv_10 = ck % n_ec;
        const bool idiv_11 = idiv_10 != 0;
        const bool idiv_12 = ck < 0;
        const bool idiv_13 = n_ec < 0;
        const bool idiv_14 = idiv_12 != idiv_13;
        const bool idiv_15 = idiv_11 && idiv_14;
        const int32_t idiv_16 = (idiv_15) ? (1) : (0);
        const int32_t h = idiv_9 - idiv_16;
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

__simt_vf__ __launch_bounds__(256) inline void simt_bf16_route_sched(__gm__ int32_t *expert_counts,
    __gm__ int32_t *expert_offsets, __gm__ int32_t *tile_base_ws, __gm__ int32_t *tile_sched, int32_t vid, int32_t V,
    int32_t H, int32_t E_per_h, int32_t Eh_pad, int32_t T_cap) {
    const int32_t t = (int32_t)simt::thread_id();
    const int32_t total_fe = H * E_per_h;
    for (int32_t fe = vid; ((V) > 0 ? fe < total_fe : fe > total_fe); fe += V) {
        const int32_t idiv_17 = fe / E_per_h;
        const int32_t idiv_18 = fe % E_per_h;
        const bool idiv_19 = idiv_18 != 0;
        const bool idiv_20 = fe < 0;
        const bool idiv_21 = E_per_h < 0;
        const bool idiv_22 = idiv_20 != idiv_21;
        const bool idiv_23 = idiv_19 && idiv_22;
        const int32_t idiv_24 = (idiv_23) ? (1) : (0);
        const int32_t h_fe = idiv_17 - idiv_24;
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
            const int32_t idiv_25 = sub / 256;
            const int32_t idiv_26 = sub % 256;
            const bool idiv_27 = idiv_26 != 0;
            const bool idiv_28 = sub < 0;
            const bool idiv_30 = idiv_28 != false;
            const bool idiv_31 = idiv_27 && idiv_30;
            const int32_t idiv_32 = (idiv_31) ? (1) : (0);
            const int32_t n_t_fe = idiv_25 - idiv_32;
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

__simt_vf__ __launch_bounds__(256) inline void simt_bf16_route_scatter_slice(__gm__ int32_t *topk_indices,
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
                    const int32_t idiv_33 = i / 8;
                    const int32_t idiv_34 = i % 8;
                    const bool idiv_35 = idiv_34 != 0;
                    const bool idiv_36 = i < 0;
                    const bool idiv_38 = idiv_36 != false;
                    const bool idiv_39 = idiv_35 && idiv_38;
                    const int32_t idiv_40 = (idiv_39) ? (1) : (0);
                    const int32_t div = idiv_33 - idiv_40;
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

__aicore__ inline void vf_fill_ones_f32_1(__ubuf__ float *dst) {
    __VEC_SCOPE__ {
        vector_f32 ones;
        vbr(ones, (float)(1.0f));
        vsts((vector_u32 &)ones, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void vf_swiglu7(
    __ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16, __ubuf__ bfloat16_t *h_bf16, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t n_pkts = Min(Max(n_rows, 0), 64) * 2;
        for (uint16_t p = 0; p < n_pkts; p += 1) {
            const int32_t off = p * 64;
            vector_f32 g;
            vector_bf16 g_unpacked;
            vlds(g_unpacked, (__ubuf__ bfloat16_t *)g_bf16, off, UNPK_B16);
            vcvt(g, g_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 u;
            vector_bf16 u_unpacked;
            vlds(u_unpacked, (__ubuf__ bfloat16_t *)u_bf16, off, UNPK_B16);
            vcvt(u, u_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 g_1;
            vmins(g_1, g, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_1;
            vmins(u_1, u, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_2;
            vmaxs(u_2, u_1, (float)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t;
            vmuls(t, g_1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u1;
            vadds(u1, u_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t_1;
            vmins(t_1, t, (float)(80.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 num;
            vmul(num, g_1, u1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 exp_;
            vexp(exp_, t_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 den;
            vadds(den, exp_, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 res;
            vdiv(res, num, den, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 res_narrowed;
            vcvt(res_narrowed, res, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vsts((vector_u16 &)res_narrowed, (__ubuf__ uint16_t *)h_bf16, off, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_zero_i32_1(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z;
        vbr(z, (int32_t)(0));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void vf_zero_i32_4(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z;
        vbr(z, (int32_t)(0));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (64)), 0, NORM_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (128)), 0, NORM_B32, pset_b8(PAT_ALL));
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (192)), 0, NORM_B32, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void vf_swiglu7_1(
    __ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16, __ubuf__ bfloat16_t *h_bf16, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t n_pkts = Min(n_rows, 64) * 2;
        for (uint16_t p = 0; p < n_pkts; p += 1) {
            const int32_t off = p * 64;
            vector_f32 g;
            vector_bf16 g_unpacked;
            vlds(g_unpacked, (__ubuf__ bfloat16_t *)g_bf16, off, UNPK_B16);
            vcvt(g, g_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 u;
            vector_bf16 u_unpacked;
            vlds(u_unpacked, (__ubuf__ bfloat16_t *)u_bf16, off, UNPK_B16);
            vcvt(u, u_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 g_1;
            vmins(g_1, g, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_1;
            vmins(u_1, u, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_2;
            vmaxs(u_2, u_1, (float)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t;
            vmuls(t, g_1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u1;
            vadds(u1, u_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t_1;
            vmins(t_1, t, (float)(80.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 num;
            vmul(num, g_1, u1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 exp_;
            vexp(exp_, t_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 den;
            vadds(den, exp_, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 res;
            vdiv(res, num, den, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 res_narrowed;
            vcvt(res_narrowed, res, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vsts((vector_u16 &)res_narrowed, (__ubuf__ uint16_t *)h_bf16, off, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_swiglu7_slice(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ bfloat16_t *h_bf16, int32_t row_off, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t r0 = Min(row_off, 96);
        const int32_t base_off = r0 * 128;
        const int32_t n_pkts = Max(n_rows, 0) * 2;
        for (uint16_t p = 0; p < n_pkts; p += 1) {
            const int32_t off = p * 64;
            const int32_t add = base_off + off;
            vector_f32 g;
            vector_bf16 g_unpacked;
            vlds(g_unpacked, (__ubuf__ bfloat16_t *)g_bf16, add, UNPK_B16);
            vcvt(g, g_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 u;
            vector_bf16 u_unpacked;
            vlds(u_unpacked, (__ubuf__ bfloat16_t *)u_bf16, add, UNPK_B16);
            vcvt(u, u_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);
            vector_f32 g_1;
            vmins(g_1, g, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_1;
            vmins(u_1, u, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u_2;
            vmaxs(u_2, u_1, (float)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t;
            vmuls(t, g_1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 u1;
            vadds(u1, u_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 t_1;
            vmins(t_1, t, (float)(80.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 num;
            vmul(num, g_1, u1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 exp_;
            vexp(exp_, t_1, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 den;
            vadds(den, exp_, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);
            vector_f32 res;
            vdiv(res, num, den, pset_b8(PAT_ALL), MODE_ZEROING);
            vector_bf16 res_narrowed;
            vcvt(res_narrowed, res, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vsts((vector_u16 &)res_narrowed, (__ubuf__ uint16_t *)h_bf16, off, PK_B32, pset_b8(PAT_ALL));
        }
    }
}

__aicore__ inline void vf_unpermute_4x8_512(__ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk,
    __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) {
            const int32_t rows = Min(Max(n_rows, 1), 4);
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

__aicore__ inline void vf_unpermute_4x8_512_1(
    __ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk, __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf) {
    __VEC_SCOPE__ {
        vector_f32 z_f32;
        vbr(z_f32, (float)(0.0f));
        for (uint16_t ti = 0; ti < 4; ti += 1) {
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

__aicore__ inline void vf_unpermute_4x8_512_2(__ubuf__ bfloat16_t *y_in, __ubuf__ float *prob_chunk,
    __ubuf__ int32_t *r2s_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 4);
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

__aicore__ inline void local_moe_ffn_bf16_d512_vec(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_, GM_ADDR w_up_, GM_ADDR w_down_, GM_ADDR x_shared_, GM_ADDR w_sh_fc1_, GM_ADDR w_sh_fc2_,
    GM_ADDR w_mod_fc1_, GM_ADDR w_mod_fc2_, GM_ADDR sorted_output_, GM_ADDR sh_ws_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_WS_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, int32_t D_expert, int32_t D_hidden_sh,
    int32_t D_inter_sh, int32_t Sh_fc1_rows, GM_ADDR workspace) {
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
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(0), (uint64_t)(32768));
    const Tensor<int32_t, Position::UB> ub_idx((uint64_t)(65536));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_work((uint64_t)(131584), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_h_bf16((uint64_t)(197120), (uint64_t)(8192));
    const Tensor<int32_t, Position::UB> r2s_win_ub((uint64_t)(213504));
    const Tensor<int32_t, Position::UB> r2s_win_chunks = r2s_win_ub;
    const Tensor<float, Position::UB> prob_win_ub((uint64_t)(215552));
    const Tensor<float, Position::UB> prob_win_chunks = prob_win_ub;
    const Tensor<float, Position::UB> ones_f32_ub((uint64_t)(217600));
    const Tensor<float, Position::UB> poll_f32_ub((uint64_t)(217856));
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_idx_ready;
    SEvent<PIPE_S, PIPE_MTE2, 0, 0> ev_idx_s2m2;
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_r_v2s;
    SEvent<PIPE_S, PIPE_V, 0, 0> ev_r_s2v;
    SEvent<PIPE_V, PIPE_MTE2, 0, 2> ev_r_v2m2;
    SEvent<PIPE_V, PIPE_MTE3, 0, 2> ev_r_v2m3;
    SEvent<PIPE_MTE3, PIPE_V, 0, 2> ev_r_m32v;
    SEvent<PIPE_S, PIPE_MTE3, 0, 0> ev_r_s2m3;
    SEvent<PIPE_MTE3, PIPE_S, 0, 0> ev_r_off_m32s;
    DEvent<PIPE_MTE2, PIPE_MTE3, 0, 0, 1> ev_g_ready;
    DEvent<PIPE_MTE3, PIPE_MTE2, 2, 0, 1> ev_g_valid;
    SEvent<PIPE_MTE3, PIPE_MTE2, 0, 2> ev_work_m32m2;
    SEvent<PIPE_V, PIPE_MTE2, 0, 2> ev_work_v2m2;
    DEvent<PIPE_MTE2, PIPE_V, 0, 0, 1> ev_gu_ready;
    DEvent<PIPE_V, PIPE_MTE2, 2, 0, 1> ev_gu_valid;
    DEvent<PIPE_V, PIPE_MTE3, 0, 0, 1> ev_h_ready;
    DEvent<PIPE_MTE3, PIPE_V, 2, 0, 1> ev_h_valid;
    const int32_t mul_1 = G2_tile_m * 512;
    const int32_t mul_179 = mul_1 * 2;
    const GMTensor<bfloat16_t> x_ws((__gm__ bfloat16_t *)(workspace + (0)));
    const int32_t mul_2 = G2_hrows * 128;
    const int32_t add_581 = mul_179 + (mul_2 * 2);
    const GMTensor<bfloat16_t> h_ws((__gm__ bfloat16_t *)(workspace + (mul_179)));
    const int32_t add_582 = add_581 + 1024;
    const GMTensor<float> head_done((__gm__ float *)(workspace + (add_581)));
    const int32_t mul_3 = VH * Eh_pad;
    const int32_t mul_181 = mul_3 * 4;
    const int32_t add_583 = add_582 + mul_181;
    const GMTensor<int32_t> local_hist((__gm__ int32_t *)(workspace + (add_582)));
    const int32_t add_584 = add_583 + mul_181;
    const GMTensor<int32_t> core_base((__gm__ int32_t *)(workspace + (add_583)));
    const int32_t mul_5 = H * Eh_pad;
    const int32_t mul_183 = mul_5 * 4;
    const int32_t add_585 = add_584 + mul_183;
    const GMTensor<int32_t> expert_counts((__gm__ int32_t *)(workspace + (add_584)));
    const GMTensor<int32_t> expert_offsets((__gm__ int32_t *)(workspace + (add_585)));
    const GMTensor<int32_t> tile_base_ws((__gm__ int32_t *)(workspace + (add_585 + mul_183)));
    // sync.mutex vc id=0: the producer side; its 2 tokens are drained before the return
    VEC_READY<PIPE_V>(1);
    VEC_READY<PIPE_V>(1);
    // sync.mutex vc id=2: the producer side; its 2 tokens are drained before the return
    const int32_t n_exp_chunks = D_expert / 128;
    const int32_t n_sh_chunks = D_inter_sh / 128;
    const int32_t idiv_89 = M0 / 128;
    const int32_t idiv_90 = M0 % 128;
    const bool idiv_91 = idiv_90 != 0;
    const bool idiv_92 = M0 < 0;
    const bool idiv_94 = idiv_92 == false;
    const bool idiv_95 = idiv_91 && idiv_94;
    const int32_t idiv_96 = (idiv_95) ? (1) : (0);
    const int32_t t0_sh = idiv_89 + idiv_96;
    const int32_t idiv_97 = M1 / 128;
    const int32_t idiv_98 = M1 % 128;
    const bool idiv_99 = idiv_98 != 0;
    const bool idiv_100 = M1 < 0;
    const bool idiv_102 = idiv_100 == false;
    const bool idiv_103 = idiv_99 && idiv_102;
    const int32_t idiv_104 = (idiv_103) ? (1) : (0);
    const int32_t t1_sh = idiv_97 + idiv_104;
    const int32_t idiv_105 = M2 / 128;
    const int32_t idiv_106 = M2 % 128;
    const bool idiv_107 = idiv_106 != 0;
    const bool idiv_108 = M2 < 0;
    const bool idiv_110 = idiv_108 == false;
    const bool idiv_111 = idiv_107 && idiv_110;
    const int32_t idiv_112 = (idiv_111) ? (1) : (0);
    const int32_t t2_sh = idiv_105 + idiv_112;
    const int32_t add = t0_sh + t1_sh;
    const int32_t total_sh_tiles = add + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_113 = rem_sh_tiles / G;
    const int32_t idiv_114 = rem_sh_tiles % G;
    const bool idiv_115 = idiv_114 != 0;
    const bool idiv_116 = rem_sh_tiles < 0;
    const bool idiv_117 = G < 0;
    const bool idiv_118 = idiv_116 == idiv_117;
    const bool idiv_119 = idiv_115 && idiv_118;
    const int32_t idiv_120 = (idiv_119) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_113 + idiv_120;
    const int32_t idiv_121 = my_sh_tiles / 2;
    const int32_t idiv_122 = my_sh_tiles % 2;
    const bool idiv_123 = idiv_122 != 0;
    const bool idiv_124 = my_sh_tiles < 0;
    const bool idiv_126 = idiv_124 == false;
    const bool idiv_127 = idiv_123 && idiv_126;
    const int32_t idiv_128 = (idiv_127) ? (1) : (0);
    const int32_t n_sh_waves = idiv_121 + idiv_128;
    const bool cmp = has_mod != 0;
    int32_t n_sh_stripes_state = 0;
    if (cmp) {
        n_sh_stripes_state = n_sh_chunks * 2;
    } else {
        n_sh_stripes_state = n_sh_chunks;
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state);
    int32_t n_sh_pairs_state = 0;
    if (cmp) {
        n_sh_pairs_state = n_sh_chunks;
    } else {
        n_sh_pairs_state = n_sh_chunks / 2;
    }
    const int32_t n_sh_pairs = (int32_t)(n_sh_pairs_state);
    ascrip::vf_fill_ones_f32_1(ones_f32_ub.ptr());
    const int32_t idiv_129 = S / 16;
    const int32_t idiv_130 = S % 16;
    const bool idiv_131 = idiv_130 != 0;
    const bool idiv_135 = idiv_131 && true;
    const int32_t idiv_136 = (idiv_135) ? (1) : (0);
    const int32_t s_blocks = idiv_129 + idiv_136;
    const int32_t idiv_137 = s_blocks / V;
    const int32_t idiv_138 = s_blocks % V;
    const bool idiv_139 = idiv_138 != 0;
    const bool idiv_141 = V < 0;
    const bool idiv_142 = false != idiv_141;
    const bool idiv_143 = idiv_139 && idiv_142;
    const int32_t idiv_144 = (idiv_143) ? (1) : (0);
    const int32_t q_blk = idiv_137 - idiv_144;
    const int32_t rm_blk = s_blocks - (q_blk * V);
    const int32_t b_lo = (vid * q_blk) + Min(vid, rm_blk);
    const bool cmp_74 = vid < rm_blk;
    int32_t extra_b_2_state = 0;
    if (cmp_74) {
        extra_b_2_state = 1;
    } else {
        extra_b_2_state = 0;
    }
    const int32_t extra_b_2 = (int32_t)(extra_b_2_state);
    const int32_t b_hi = (b_lo + q_blk) + extra_b_2;
    const int32_t r_s_lo = Min(b_lo * 16, S);
    const int32_t r_s_hi = Min(b_hi * 16, S);
    const int32_t n_route_elems = Max(0, r_s_hi - r_s_lo) * 8;
    const int32_t sb_sh_row = sb * 64;
    const Tensor<bfloat16_t, Position::UB> slot_399 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_268 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> sh_h_ub0 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> slot_400 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> view_269 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> sh_h_ub1 = ub_work.slot[1];
    const Tensor<bfloat16_t, Position::UB> slot_401 = ub_work.slot[0];
    const Tensor<bfloat16_t, Position::UB> view_270 = ub_work.slot[0][8192];
    const Tensor<int32_t, Position::UB> view_271 = ub_work.slot[0].as<int32_t>()[4096];
    const Tensor<int32_t, Position::UB> route_ub = ub_work.slot[0].as<int32_t>()[4096];
    const bool cmp_75 = my_sh_tiles >= 2;
    int32_t w0_interleave_4_state = 0;
    int32_t w0_local_vm0_4_state = 0;
    int32_t w0_local_vm1_4_state = 0;
    int32_t w0_ws_base0_4_state = 0;
    int32_t w0_ws_base1_4_state = 0;
    if (cmp_75) {
        const bool cmp_76 = rgid < t0_sh;
        int32_t mod_id_23_state = 0;
        int32_t vm_23_state = 0;
        if (cmp_76) {
            const int32_t row_start_19 = rgid * 128;
            const int32_t vm_19 = Min(128, M0 - row_start_19);
            mod_id_23_state = 0;
            vm_23_state = vm_19;
        } else {
            const bool cmp_77 = rgid < add;
            int32_t mod_id_22_state = 0;
            int32_t vm_22_state = 0;
            if (cmp_77) {
                const int32_t local_t_6 = rgid - t0_sh;
                const int32_t row_start_20 = M0 + (local_t_6 * 128);
                const int32_t vm_20 = Min(128, (M0 + M1) - row_start_20);
                mod_id_22_state = 1;
                vm_22_state = vm_20;
            } else {
                const int32_t local_t_7 = (rgid - t0_sh) - t1_sh;
                const int32_t add_147 = M0 + M1;
                const int32_t row_start_21 = add_147 + (local_t_7 * 128);
                const int32_t vm_21 = Min(128, (add_147 + M2) - row_start_21);
                mod_id_22_state = 2;
                vm_22_state = vm_21;
            }
            const int32_t mod_id_22 = (int32_t)(mod_id_22_state);
            const int32_t vm_22 = (int32_t)(vm_22_state);
            mod_id_23_state = mod_id_22;
            vm_23_state = vm_22;
        }
        const int32_t mod_id_23 = (int32_t)(mod_id_23_state);
        const int32_t vm_23 = (int32_t)(vm_23_state);
        const int32_t sh_tid_4 = rgid + G;
        const bool cmp_78 = sh_tid_4 < t0_sh;
        int32_t mod_id_29_state = 0;
        int32_t vm_29_state = 0;
        if (cmp_78) {
            const int32_t row_start_25 = sh_tid_4 * 128;
            const int32_t vm_25 = Min(128, M0 - row_start_25);
            mod_id_29_state = 0;
            vm_29_state = vm_25;
        } else {
            const bool cmp_79 = sh_tid_4 < add;
            int32_t mod_id_28_state = 0;
            int32_t vm_28_state = 0;
            if (cmp_79) {
                const int32_t local_t_8 = sh_tid_4 - t0_sh;
                const int32_t row_start_26 = M0 + (local_t_8 * 128);
                const int32_t vm_26 = Min(128, (M0 + M1) - row_start_26);
                mod_id_28_state = 1;
                vm_28_state = vm_26;
            } else {
                const int32_t local_t_9 = (sh_tid_4 - t0_sh) - t1_sh;
                const int32_t add_152 = M0 + M1;
                const int32_t row_start_27 = add_152 + (local_t_9 * 128);
                const int32_t vm_27 = Min(128, (add_152 + M2) - row_start_27);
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
        const bool cmp_80 = has_mod == 0;
        int32_t w0_pair_ok_4_state = 0;
        if (cmp_80) {
            w0_pair_ok_4_state = 1;
        } else {
            const bool cmp_81 = mod_id_23 == mod_id_29;
            int32_t w0_pair_ok_3_state = 0;
            if (cmp_81) {
                w0_pair_ok_3_state = 1;
            } else {
                w0_pair_ok_3_state = 0;
            }
            w0_pair_ok_4_state = (int32_t)(w0_pair_ok_3_state);
        }
        const int32_t w0_pair_ok_4 = (int32_t)(w0_pair_ok_4_state);
        const bool cmp_82 = w0_pair_ok_4 != 0;
        int32_t w0_interleave_3_state = 0;
        int32_t w0_local_vm0_3_state = 0;
        int32_t w0_local_vm1_3_state = 0;
        int32_t w0_ws_base0_3_state = 0;
        int32_t w0_ws_base1_3_state = 0;
        if (cmp_82) {
            const bool cmp_83 = vm_23 > 64;
            bool choice_6_state = false;
            if (cmp_83) {
                choice_6_state = vm_29 > 64;
            } else {
                choice_6_state = false;
            }
            const bool choice_6 = (bool)(choice_6_state);
            int32_t w0_interleave_2_state = 0;
            int32_t w0_local_vm0_2_state = 0;
            int32_t w0_local_vm1_2_state = 0;
            int32_t w0_ws_base0_2_state = 0;
            int32_t w0_ws_base1_2_state = 0;
            if (choice_6) {
                const int32_t w0_local_vm0_1 = Min(64, Max(vm_23 - sb_sh_row, 0));
                const int32_t w0_local_vm1_1 = Min(64, Max(vm_29 - sb_sh_row, 0));
                const int32_t mul_34 = gid * M_max;
                const int32_t w0_ws_base0_1 = mul_34 * n_sh_stripes;
                const int32_t w0_ws_base1_1 = (mul_34 + 1) * n_sh_stripes;
                w0_interleave_2_state = 1;
                w0_local_vm0_2_state = w0_local_vm0_1;
                w0_local_vm1_2_state = w0_local_vm1_1;
                w0_ws_base0_2_state = w0_ws_base0_1;
                w0_ws_base1_2_state = w0_ws_base1_1;
            } else {
                w0_interleave_2_state = 0;
                w0_local_vm0_2_state = 0;
                w0_local_vm1_2_state = 0;
                w0_ws_base0_2_state = 0;
                w0_ws_base1_2_state = 0;
            }
            const int32_t w0_interleave_2 = (int32_t)(w0_interleave_2_state);
            const int32_t w0_local_vm0_2 = (int32_t)(w0_local_vm0_2_state);
            const int32_t w0_local_vm1_2 = (int32_t)(w0_local_vm1_2_state);
            const int32_t w0_ws_base0_2 = (int32_t)(w0_ws_base0_2_state);
            const int32_t w0_ws_base1_2 = (int32_t)(w0_ws_base1_2_state);
            w0_interleave_3_state = w0_interleave_2;
            w0_local_vm0_3_state = w0_local_vm0_2;
            w0_local_vm1_3_state = w0_local_vm1_2;
            w0_ws_base0_3_state = w0_ws_base0_2;
            w0_ws_base1_3_state = w0_ws_base1_2;
        } else {
            w0_interleave_3_state = 0;
            w0_local_vm0_3_state = 0;
            w0_local_vm1_3_state = 0;
            w0_ws_base0_3_state = 0;
            w0_ws_base1_3_state = 0;
        }
        const int32_t w0_interleave_3 = (int32_t)(w0_interleave_3_state);
        const int32_t w0_local_vm0_3 = (int32_t)(w0_local_vm0_3_state);
        const int32_t w0_local_vm1_3 = (int32_t)(w0_local_vm1_3_state);
        const int32_t w0_ws_base0_3 = (int32_t)(w0_ws_base0_3_state);
        const int32_t w0_ws_base1_3 = (int32_t)(w0_ws_base1_3_state);
        w0_interleave_4_state = w0_interleave_3;
        w0_local_vm0_4_state = w0_local_vm0_3;
        w0_local_vm1_4_state = w0_local_vm1_3;
        w0_ws_base0_4_state = w0_ws_base0_3;
        w0_ws_base1_4_state = w0_ws_base1_3;
    } else {
        w0_interleave_4_state = 0;
        w0_local_vm0_4_state = 0;
        w0_local_vm1_4_state = 0;
        w0_ws_base0_4_state = 0;
        w0_ws_base1_4_state = 0;
    }
    const int32_t w0_interleave_4 = (int32_t)(w0_interleave_4_state);
    const int32_t w0_local_vm0_4 = (int32_t)(w0_local_vm0_4_state);
    const int32_t w0_local_vm1_4 = (int32_t)(w0_local_vm1_4_state);
    const int32_t w0_ws_base0_4 = (int32_t)(w0_ws_base0_4_state);
    const int32_t w0_ws_base1_4 = (int32_t)(w0_ws_base1_4_state);
    const bool cmp_85 = M_sh > 0;
    int32_t n_hist_sl_2_state = 0;
    int32_t n_scat_sl_2_state = 0;
    if (cmp_85) {
        n_hist_sl_2_state = 8;
        n_scat_sl_2_state = 16;
    } else {
        n_hist_sl_2_state = 1;
        n_scat_sl_2_state = 1;
    }
    const int32_t n_hist_sl_2 = (int32_t)(n_hist_sl_2_state);
    const int32_t n_scat_sl_2 = (int32_t)(n_scat_sl_2_state);
    const bool cmp_86 = S > 800000;
    int32_t beats_per_hist_2_state = 0;
    if (cmp_86) {
        beats_per_hist_2_state = 2;
    } else {
        beats_per_hist_2_state = 1;
    }
    const int32_t beats_per_hist_2 = (int32_t)(beats_per_hist_2_state);
    const int32_t idiv_145 = n_route_elems / n_hist_sl_2;
    const int32_t idiv_146 = n_route_elems % n_hist_sl_2;
    const bool idiv_147 = idiv_146 != 0;
    const bool idiv_148 = n_route_elems < 0;
    const bool idiv_150 = idiv_148 == false;
    const bool idiv_151 = idiv_147 && idiv_150;
    const int32_t idiv_152 = (idiv_151) ? (1) : (0);
    const int32_t hist_sz = idiv_145 + idiv_152;
    int32_t gu_beat_0a_v_6_state = 0;
    int32_t w0_drained_6_state = 0;
    for (int32_t h_hist = 0; h_hist < H; h_hist += 1) {
        const int32_t gu_beat_0a_v_carry = (int32_t)(gu_beat_0a_v_6_state);
        const int32_t w0_drained_carry = (int32_t)(w0_drained_6_state);
        int32_t gu_beat_0a_v_5_state = gu_beat_0a_v_carry;
        int32_t w0_drained_5_state = w0_drained_carry;
        for (int32_t sl_h = 0; sl_h < n_hist_sl_2; sl_h += 1) {
            const int32_t gu_beat_0a_v_carry_1 = (int32_t)(gu_beat_0a_v_5_state);
            const int32_t w0_drained_carry_1 = (int32_t)(w0_drained_5_state);
            const int32_t i_lo_h = Min(sl_h * hist_sz, n_route_elems);
            const int32_t i_hi_h = Min(i_lo_h + hist_sz, n_route_elems);
            const bool cmp_87 = sl_h == 0;
            int32_t is_first_h_2_state = 0;
            if (cmp_87) {
                is_first_h_2_state = 1;
            } else {
                is_first_h_2_state = 0;
            }
            const int32_t is_first_h_2 = (int32_t)(is_first_h_2_state);
            bool choice_7_state = false;
            if (cmp_87) {
                choice_7_state = true;
            } else {
                choice_7_state = i_lo_h < i_hi_h;
            }
            const bool choice_7 = (bool)(choice_7_state);
            if (choice_7) {
                simt::launch<ascrip::simt_bf16_route_hist_slice>(256, topk_indices.ptr(), local_hist.ptr(),
                    route_ub.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(h_hist), (int32_t)(E_per_h),
                    (int32_t)(Eh_pad), (int32_t)(S_topk), (int32_t)(r_s_lo), (int32_t)(i_lo_h), (int32_t)(i_hi_h),
                    (int32_t)(is_first_h_2), (int32_t)(H), (int32_t)(VH));
            }
            const bool cmp_90 = w0_interleave_4 != 0;
            int32_t gu_beat_0a_v_4_state = 0;
            int32_t w0_drained_4_state = 0;
            if (cmp_90) {
                int32_t gu_beat_0a_v_3_state = gu_beat_0a_v_carry_1;
                int32_t w0_drained_3_state = w0_drained_carry_1;
                for (int32_t _bh = 0; _bh < beats_per_hist_2; _bh += 1) {
                    const int32_t gu_beat_0a_v_carry_2 = (int32_t)(gu_beat_0a_v_3_state);
                    const int32_t w0_drained_carry_2 = (int32_t)(w0_drained_3_state);
                    const bool cmp_91 = w0_drained_carry_2 < n_sh_stripes;
                    int32_t gu_beat_0a_v_2_state = 0;
                    int32_t w0_drained_2_state = 0;
                    if (cmp_91) {
                        WAIT_CUBE<PIPE_S>(1);
                        ev_h_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_402 = ub_cv_g.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> view_272 = ub_cv_g.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> slot_403 = ub_cv_g.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> view_273 = ub_cv_g.get(gu_beat_0a_v_carry_2)[8192];
                        ascrip::vf_swiglu7(view_272.ptr(), view_273.ptr(), sh_h_ub0.ptr(), (int32_t)(w0_local_vm0_4));
                        ev_h_ready.set();
                        ev_h_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_404 = ub_cv_u.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> view_274 = ub_cv_u.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> slot_405 = ub_cv_u.get(gu_beat_0a_v_carry_2);
                        const Tensor<bfloat16_t, Position::UB> view_275 = ub_cv_u.get(gu_beat_0a_v_carry_2)[8192];
                        ascrip::vf_swiglu7(view_274.ptr(), view_275.ptr(), sh_h_ub1.ptr(), (int32_t)(w0_local_vm1_4));
                        ev_h_ready.set();
                        VEC_READY<PIPE_V>(1);
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_276 =
                            sh_ws[(((w0_ws_base0_4 + w0_drained_carry_2) * 16384) + (sb_sh_row * 128))];
                        ub_to_gm_pad(view_276, sh_h_ub0, 1, (w0_local_vm0_4 * 128) * 2, 0, 0, 4);
                        ev_h_valid.set();
                        ev_h_ready.wait();
                        const GMTensor<bfloat16_t> view_277 =
                            sh_ws[(((w0_ws_base1_4 + w0_drained_carry_2) * 16384) + (sb_sh_row * 128))];
                        ub_to_gm_pad(view_277, sh_h_ub1, 1, (w0_local_vm1_4 * 128) * 2, 0, 0, 4);
                        ev_h_valid.set();
                        const int32_t gu_beat_0a_v_1 = gu_beat_0a_v_carry_2 + 1;
                        const int32_t w0_drained_1 = w0_drained_carry_2 + 1;
                        gu_beat_0a_v_2_state = gu_beat_0a_v_1;
                        w0_drained_2_state = w0_drained_1;
                    } else {
                        gu_beat_0a_v_2_state = gu_beat_0a_v_carry_2;
                        w0_drained_2_state = w0_drained_carry_2;
                    }
                    const int32_t gu_beat_0a_v_2 = (int32_t)(gu_beat_0a_v_2_state);
                    const int32_t w0_drained_2 = (int32_t)(w0_drained_2_state);
                    gu_beat_0a_v_3_state = gu_beat_0a_v_2;
                    w0_drained_3_state = w0_drained_2;
                }
                const int32_t gu_beat_0a_v_3 = (int32_t)(gu_beat_0a_v_3_state);
                const int32_t w0_drained_3 = (int32_t)(w0_drained_3_state);
                gu_beat_0a_v_4_state = gu_beat_0a_v_3;
                w0_drained_4_state = w0_drained_3;
            } else {
                gu_beat_0a_v_4_state = gu_beat_0a_v_carry_1;
                w0_drained_4_state = w0_drained_carry_1;
            }
            const int32_t gu_beat_0a_v_4 = (int32_t)(gu_beat_0a_v_4_state);
            const int32_t w0_drained_4 = (int32_t)(w0_drained_4_state);
            gu_beat_0a_v_5_state = gu_beat_0a_v_4;
            w0_drained_5_state = w0_drained_4;
        }
        const int32_t gu_beat_0a_v_5 = (int32_t)(gu_beat_0a_v_5_state);
        const int32_t w0_drained_5 = (int32_t)(w0_drained_5_state);
        gu_beat_0a_v_6_state = gu_beat_0a_v_5;
        w0_drained_6_state = w0_drained_5;
    }
    const int32_t gu_beat_0a_v_6 = (int32_t)(gu_beat_0a_v_6_state);
    const int32_t w0_drained_6 = (int32_t)(w0_drained_6_state);
    ALLVEC_READY<PIPE_V>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    simt::launch<ascrip::simt_bf16_route_scan1>(64, local_hist.ptr(), core_base.ptr(), expert_counts.ptr(),
        (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(VH));
    ALLVEC_READY<PIPE_V>(5);
    ALLVEC_WAIT<PIPE_S>(5);
    if (vid == 0) {
        const Tensor<bfloat16_t, Position::UB> slot_406 = ub_work.slot[0];
        const Tensor<bfloat16_t, Position::UB> view_278 = ub_work.slot[0][8192];
        const Tensor<int32_t, Position::UB> view_279 = ub_work.slot[0].as<int32_t>()[4096];
        const Tensor<int32_t, Position::UB> ec_ub = ub_work.slot[0].as<int32_t>()[4096];
        const Tensor<bfloat16_t, Position::UB> slot_407 = ub_work.slot[0];
        const Tensor<bfloat16_t, Position::UB> view_280 = ub_work.slot[0][8704];
        const Tensor<int32_t, Position::UB> view_281 = ub_work.slot[0].as<int32_t>()[4352];
        const Tensor<int32_t, Position::UB> eo_ub = ub_work.slot[0].as<int32_t>()[4352];
        const Tensor<bfloat16_t, Position::UB> slot_408 = ub_work.slot[0];
        const Tensor<bfloat16_t, Position::UB> view_282 = ub_work.slot[0][9216];
        const Tensor<int32_t, Position::UB> view_283 = ub_work.slot[0].as<int32_t>()[4608];
        const Tensor<int32_t, Position::UB> tb_ub = ub_work.slot[0].as<int32_t>()[4608];
        const Tensor<bfloat16_t, Position::UB> slot_409 = ub_work.slot[0];
        const Tensor<bfloat16_t, Position::UB> view_284 = ub_work.slot[0][9728];
        const Tensor<int32_t, Position::UB> view_285 = ub_work.slot[0].as<int32_t>()[4864];
        const Tensor<int32_t, Position::UB> zero_hd_i32 = ub_work.slot[0].as<int32_t>()[4864];
        const Tensor<bfloat16_t, Position::UB> slot_410 = ub_work.slot[0];
        const Tensor<bfloat16_t, Position::UB> view_286 = ub_work.slot[0][9728];
        const Tensor<float, Position::UB> view_287 = ub_work.slot[0].as<float>()[4864];
        const Tensor<float, Position::UB> zero_hd_f32 = ub_work.slot[0].as<float>()[4864];
        const Tensor<int32_t, Position::UB> meta_ub = ub_idx;
        ev_r_v2m2.set();
        ev_r_v2m2.wait();
        ascrip::vf_zero_i32_1(ub_idx.ptr());
        ascrip::vf_zero_i32_4(zero_hd_i32.ptr());
        ev_r_v2m3.set();
        ev_r_v2m3.wait();
        ub_to_gm_pad(head_done, zero_hd_f32, 1, 1024, 0, 0);
        ev_r_v2s.set();
        ev_r_v2s.wait();
        int32_t global_pos_4_state = 0;
        int32_t total_tiles_s_4_state = 0;
        for (int32_t h = 0; h < H; h += 1) {
            const int32_t global_pos_carry = (int32_t)(global_pos_4_state);
            const int32_t total_tiles_s_carry = (int32_t)(total_tiles_s_4_state);
            const Tensor<int32_t, Position::UB> view_288 = ub_work.slot[0].as<int32_t>()[4096];
            const GMTensor<int32_t> view_289 = expert_counts[(h * Eh_pad)];
            gm_to_ub_pad(view_288, view_289, 1, Eh_pad * 4, 0, 0);
            ev_idx_ready.set();
            ev_idx_ready.wait();
            int32_t global_pos_3_state = global_pos_carry;
            int32_t total_tiles_s_3_state = total_tiles_s_carry;
            for (int32_t e_l = 0; e_l < E_per_h; e_l += 1) {
                const int32_t global_pos_carry_1 = (int32_t)(global_pos_3_state);
                const int32_t total_tiles_s_carry_1 = (int32_t)(total_tiles_s_3_state);
                const Tensor<int32_t, Position::UB> point = ub_work.slot[0].as<int32_t>()[(4096 + e_l)];
                const int32_t cnt_e = point.load(0);
                const Tensor<int32_t, Position::UB> point_1 = ub_work.slot[0].as<int32_t>()[(4352 + e_l)];
                point_1.store(0, (int32_t)(global_pos_carry_1));
                const Tensor<int32_t, Position::UB> point_2 = ub_work.slot[0].as<int32_t>()[(4608 + e_l)];
                point_2.store(0, (int32_t)(total_tiles_s_carry_1));
                const bool cmp_93 = cnt_e > 0;
                int32_t global_pos_2_state = 0;
                int32_t total_tiles_s_2_state = 0;
                if (cmp_93) {
                    const int32_t idiv_153 = cnt_e / 16;
                    const int32_t idiv_154 = cnt_e % 16;
                    const bool idiv_155 = idiv_154 != 0;
                    const bool idiv_156 = cnt_e < 0;
                    const bool idiv_158 = idiv_156 == false;
                    const bool idiv_159 = idiv_155 && idiv_158;
                    const int32_t idiv_160 = (idiv_159) ? (1) : (0);
                    const int32_t idiv_161 = idiv_153 + idiv_160;
                    const int32_t align = idiv_161 * 16;
                    const int32_t global_pos_1 = global_pos_carry_1 + align;
                    const int32_t idiv_162 = cnt_e / 256;
                    const int32_t idiv_163 = cnt_e % 256;
                    const bool idiv_164 = idiv_163 != 0;
                    const bool idiv_168 = idiv_164 && idiv_158;
                    const int32_t idiv_169 = (idiv_168) ? (1) : (0);
                    const int32_t ceil_div = idiv_162 + idiv_169;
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
            const int32_t sub_173 = Eh_pad - E_per_h;
            for (int32_t e_p = 0; e_p < sub_173; e_p += 1) {
                const int32_t add_163 = E_per_h + e_p;
                const Tensor<int32_t, Position::UB> point_3 = ub_work.slot[0].as<int32_t>()[(4352 + add_163)];
                point_3.store(0, (int32_t)(0));
                const Tensor<int32_t, Position::UB> point_4 = ub_work.slot[0].as<int32_t>()[(4608 + add_163)];
                point_4.store(0, (int32_t)(0));
            }
            ev_r_s2m3.set();
            ev_r_s2m3.wait();
            const GMTensor<int32_t> view_290 = expert_offsets[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_291 = ub_work.slot[0].as<int32_t>()[4352];
            const int32_t mul_152 = Eh_pad * 4;
            ub_to_gm_pad(view_290, view_291, 1, mul_152, 0, 0);
            const GMTensor<int32_t> view_292 = tile_base_ws[(h * Eh_pad)];
            const Tensor<int32_t, Position::UB> view_293 = ub_work.slot[0].as<int32_t>()[4608];
            ub_to_gm_pad(view_292, view_293, 1, mul_152, 0, 0);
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
        const GMTensor<int32_t> view_294 = meta_out;
        ub_to_gm_pad(view_294, meta_ub, 1, 64, 0, 0);
        ev_r_m32v.set();
        ev_r_m32v.wait();
    }
    ALLVEC_READY<PIPE_MTE3>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    ev_r_s2v.set();
    ev_r_s2v.wait();
    const int32_t idiv_170 = n_route_elems / n_scat_sl_2;
    const int32_t idiv_171 = n_route_elems % n_scat_sl_2;
    const bool idiv_172 = idiv_171 != 0;
    const bool idiv_173 = n_route_elems < 0;
    const bool idiv_175 = idiv_173 == false;
    const bool idiv_176 = idiv_172 && idiv_175;
    const int32_t idiv_177 = (idiv_176) ? (1) : (0);
    const int32_t scat_sz = idiv_170 + idiv_177;
    const int32_t total_scat_steps = 1 + (H * n_scat_sl_2);
    const bool cmp_95 = my_sh_tiles > 0;
    int32_t scat_step_8_state = 0;
    if (cmp_95) {
        int32_t gu_beat_0a_v_22_state = gu_beat_0a_v_6;
        int32_t scat_step_7_state = 0;
        for (int32_t w_sh_1 = 0; w_sh_1 < n_sh_waves; w_sh_1 += 1) {
            const int32_t gu_beat_0a_v_carry_3 = (int32_t)(gu_beat_0a_v_22_state);
            const int32_t scat_step_carry = (int32_t)(scat_step_7_state);
            const int32_t m0_idx_1 = w_sh_1 * 2;
            const int32_t m1_idx_1 = m0_idx_1 + 1;
            const int32_t rgid_6 = (G - 1) - gid;
            const int32_t sh_tid_5 = rgid_6 + (m0_idx_1 * G);
            const bool cmp_96 = sh_tid_5 < t0_sh;
            int32_t mod_id_35_state = 0;
            int32_t vm_35_state = 0;
            if (cmp_96) {
                const int32_t row_start_31 = sh_tid_5 * 128;
                const int32_t vm_31 = Min(128, M0 - row_start_31);
                mod_id_35_state = 0;
                vm_35_state = vm_31;
            } else {
                const bool cmp_97 = sh_tid_5 < (t0_sh + t1_sh);
                int32_t mod_id_34_state = 0;
                int32_t vm_34_state = 0;
                if (cmp_97) {
                    const int32_t local_t_10 = sh_tid_5 - t0_sh;
                    const int32_t row_start_32 = M0 + (local_t_10 * 128);
                    const int32_t vm_32 = Min(128, (M0 + M1) - row_start_32);
                    mod_id_34_state = 1;
                    vm_34_state = vm_32;
                } else {
                    const int32_t local_t_11 = (sh_tid_5 - t0_sh) - t1_sh;
                    const int32_t add_170 = M0 + M1;
                    const int32_t row_start_33 = add_170 + (local_t_11 * 128);
                    const int32_t vm_33 = Min(128, (add_170 + M2) - row_start_33);
                    mod_id_34_state = 2;
                    vm_34_state = vm_33;
                }
                const int32_t mod_id_34 = (int32_t)(mod_id_34_state);
                const int32_t vm_34 = (int32_t)(vm_34_state);
                mod_id_35_state = mod_id_34;
                vm_35_state = vm_34;
            }
            const int32_t mod_id_35 = (int32_t)(mod_id_35_state);
            const int32_t vm_35 = (int32_t)(vm_35_state);
            const bool cmp_98 = m1_idx_1 < my_sh_tiles;
            int32_t can_pair_11_state = 0;
            int32_t vm_sh1_3_state = 0;
            if (cmp_98) {
                const int32_t sh_tid_6 = rgid_6 + (m1_idx_1 * G);
                const bool cmp_99 = sh_tid_6 < t0_sh;
                int32_t mod_id_41_state = 0;
                int32_t vm_41_state = 0;
                if (cmp_99) {
                    const int32_t row_start_37 = sh_tid_6 * 128;
                    const int32_t vm_37 = Min(128, M0 - row_start_37);
                    mod_id_41_state = 0;
                    vm_41_state = vm_37;
                } else {
                    const bool cmp_100 = sh_tid_6 < (t0_sh + t1_sh);
                    int32_t mod_id_40_state = 0;
                    int32_t vm_40_state = 0;
                    if (cmp_100) {
                        const int32_t local_t_12 = sh_tid_6 - t0_sh;
                        const int32_t row_start_38 = M0 + (local_t_12 * 128);
                        const int32_t vm_38 = Min(128, (M0 + M1) - row_start_38);
                        mod_id_40_state = 1;
                        vm_40_state = vm_38;
                    } else {
                        const int32_t local_t_13 = (sh_tid_6 - t0_sh) - t1_sh;
                        const int32_t add_175 = M0 + M1;
                        const int32_t row_start_39 = add_175 + (local_t_13 * 128);
                        const int32_t vm_39 = Min(128, (add_175 + M2) - row_start_39);
                        mod_id_40_state = 2;
                        vm_40_state = vm_39;
                    }
                    const int32_t mod_id_40 = (int32_t)(mod_id_40_state);
                    const int32_t vm_40 = (int32_t)(vm_40_state);
                    mod_id_41_state = mod_id_40;
                    vm_41_state = vm_40;
                }
                const int32_t mod_id_41 = (int32_t)(mod_id_41_state);
                const int32_t vm_41 = (int32_t)(vm_41_state);
                const bool cmp_101 = has_mod == 0;
                int32_t can_pair_10_state = 0;
                if (cmp_101) {
                    can_pair_10_state = 1;
                } else {
                    const bool cmp_102 = mod_id_35 == mod_id_41;
                    int32_t can_pair_9_state = 0;
                    if (cmp_102) {
                        can_pair_9_state = 1;
                    } else {
                        can_pair_9_state = 0;
                    }
                    can_pair_10_state = (int32_t)(can_pair_9_state);
                }
                can_pair_11_state = (int32_t)(can_pair_10_state);
                vm_sh1_3_state = vm_41;
            } else {
                can_pair_11_state = 0;
                vm_sh1_3_state = 0;
            }
            const int32_t can_pair_11 = (int32_t)(can_pair_11_state);
            const int32_t vm_sh1_3 = (int32_t)(vm_sh1_3_state);
            const bool cmp_103 = can_pair_11 != 0;
            int32_t gu_beat_0a_v_21_state = 0;
            int32_t scat_step_6_state = 0;
            if (cmp_103) {
                const int32_t local_vm0 = Min(64, Max(vm_35 - sb_sh_row, 0));
                const int32_t local_vm1 = Min(64, Max(vm_sh1_3 - sb_sh_row, 0));
                const int32_t mul_46 = gid * M_max;
                const int32_t ws_base0 = (mul_46 + m0_idx_1) * n_sh_stripes;
                const int32_t ws_base1 = (mul_46 + m1_idx_1) * n_sh_stripes;
                const bool cmp_104 = local_vm0 > 0;
                int32_t gu_beat_0a_v_15_state = 0;
                int32_t scat_step_5_state = 0;
                if (cmp_104) {
                    const bool cmp_105 = local_vm1 > 0;
                    int32_t gu_beat_0a_v_10_state = 0;
                    int32_t scat_step_4_state = 0;
                    if (cmp_105) {
                        const bool cmp_106 = w_sh_1 == 0;
                        bool choice_8_state = false;
                        if (cmp_106) {
                            choice_8_state = w0_interleave_4 != 0;
                        } else {
                            choice_8_state = false;
                        }
                        const bool choice_8 = (bool)(choice_8_state);
                        int32_t s_start_1_state = 0;
                        if (choice_8) {
                            s_start_1_state = w0_drained_6;
                        } else {
                            s_start_1_state = 0;
                        }
                        const int32_t s_start_1 = (int32_t)(s_start_1_state);
                        int32_t gu_beat_0a_v_8_state = gu_beat_0a_v_carry_3;
                        int32_t scat_step_3_state = scat_step_carry;
                        for (int32_t s_sh_2 = s_start_1; s_sh_2 < n_sh_stripes; s_sh_2 += 1) {
                            const int32_t gu_beat_0a_v_carry_4 = (int32_t)(gu_beat_0a_v_8_state);
                            const int32_t scat_step_carry_1 = (int32_t)(scat_step_3_state);
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_411 = ub_cv_g.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> view_295 = ub_cv_g.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> slot_412 = ub_cv_g.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> view_296 = ub_cv_g.get(gu_beat_0a_v_carry_4)[8192];
                            ascrip::vf_swiglu7_1(view_295.ptr(), view_296.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm0));
                            ev_h_ready.set();
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_413 = ub_cv_u.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> view_297 = ub_cv_u.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> slot_414 = ub_cv_u.get(gu_beat_0a_v_carry_4);
                            const Tensor<bfloat16_t, Position::UB> view_298 = ub_cv_u.get(gu_beat_0a_v_carry_4)[8192];
                            ascrip::vf_swiglu7_1(view_297.ptr(), view_298.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm1));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_299 =
                                sh_ws[(((ws_base0 + s_sh_2) * 16384) + (sb_sh_row * 128))];
                            ub_to_gm_pad(view_299, sh_h_ub0, 1, (local_vm0 * 128) * 2, 0, 0, 4);
                            ev_h_valid.set();
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_300 =
                                sh_ws[(((ws_base1 + s_sh_2) * 16384) + (sb_sh_row * 128))];
                            ub_to_gm_pad(view_300, sh_h_ub1, 1, (local_vm1 * 128) * 2, 0, 0, 4);
                            ev_h_valid.set();
                            const int32_t gu_beat_0a_v_7 = gu_beat_0a_v_carry_4 + 1;
                            const bool cmp_108 = scat_step_carry_1 < total_scat_steps;
                            int32_t scat_step_2_state = 0;
                            if (cmp_108) {
                                if (scat_step_carry_1 == 0) {
                                    simt::launch<ascrip::simt_bf16_route_sched>(256, expert_counts.ptr(),
                                        expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid),
                                        (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                        (int32_t)(T_cap));
                                } else {
                                    const int32_t s_idx = scat_step_carry_1 - 1;
                                    const int32_t idiv_178 = s_idx / n_scat_sl_2;
                                    const int32_t idiv_179 = s_idx % n_scat_sl_2;
                                    const bool idiv_180 = idiv_179 != 0;
                                    const bool idiv_181 = s_idx < 0;
                                    const bool idiv_183 = idiv_181 != false;
                                    const bool idiv_184 = idiv_180 && idiv_183;
                                    const int32_t idiv_185 = (idiv_184) ? (1) : (0);
                                    const int32_t h_s = idiv_178 - idiv_185;
                                    const int32_t sl_s = s_idx - (h_s * n_scat_sl_2);
                                    const int32_t i_lo_s = Min(sl_s * scat_sz, n_route_elems);
                                    const int32_t i_hi_s = Min(i_lo_s + scat_sz, n_route_elems);
                                    const bool cmp_110 = sl_s == 0;
                                    int32_t is_first_s_2_state = 0;
                                    if (cmp_110) {
                                        is_first_s_2_state = 1;
                                    } else {
                                        is_first_s_2_state = 0;
                                    }
                                    const int32_t is_first_s_2 = (int32_t)(is_first_s_2_state);
                                    const int32_t sub_191 = n_scat_sl_2 + -1;
                                    const bool cmp_111 = sl_s == sub_191;
                                    int32_t is_last_s_2_state = 0;
                                    if (cmp_111) {
                                        is_last_s_2_state = 1;
                                    } else {
                                        is_last_s_2_state = 0;
                                    }
                                    const int32_t is_last_s_2 = (int32_t)(is_last_s_2_state);
                                    if (i_lo_s < i_hi_s) {
                                        simt::launch<ascrip::simt_bf16_route_scatter_slice>(256, topk_indices.ptr(),
                                            core_base.ptr(), expert_offsets.ptr(), row_to_sorted_pos.ptr(),
                                            sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V),
                                            (int32_t)(h_s), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                            (int32_t)(S_topk), (int32_t)(S_pad_topk), (int32_t)(r_s_lo),
                                            (int32_t)(i_lo_s), (int32_t)(i_hi_s), (int32_t)(is_first_s_2),
                                            (int32_t)(is_last_s_2), (int32_t)(VH), (int32_t)(N_cap));
                                    }
                                }
                                scat_step_2_state = scat_step_carry_1 + 1;
                            } else {
                                scat_step_2_state = scat_step_carry_1;
                            }
                            const int32_t scat_step_2 = (int32_t)(scat_step_2_state);
                            gu_beat_0a_v_8_state = gu_beat_0a_v_7;
                            scat_step_3_state = scat_step_2;
                        }
                        const int32_t gu_beat_0a_v_8 = (int32_t)(gu_beat_0a_v_8_state);
                        const int32_t scat_step_3 = (int32_t)(scat_step_3_state);
                        gu_beat_0a_v_10_state = gu_beat_0a_v_8;
                        scat_step_4_state = scat_step_3;
                    } else {
                        int32_t gu_beat_0a_v_9_state = gu_beat_0a_v_carry_3;
                        for (int32_t s_pair = 0; s_pair < n_sh_pairs; s_pair += 1) {
                            const int32_t gb_carry = (int32_t)(gu_beat_0a_v_9_state);
                            const int32_t s0 = s_pair * 2;
                            const int32_t s1 = s0 + 1;
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_415 = ub_cv_g.get(gb_carry);
                            const Tensor<bfloat16_t, Position::UB> view_301 = ub_cv_g.get(gb_carry);
                            const Tensor<bfloat16_t, Position::UB> slot_416 = ub_cv_g.get(gb_carry);
                            const Tensor<bfloat16_t, Position::UB> view_302 = ub_cv_g.get(gb_carry)[8192];
                            ascrip::vf_swiglu7_1(view_301.ptr(), view_302.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm0));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb = gb_carry + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_303 =
                                sh_ws[(((ws_base0 + s0) * 16384) + (sb_sh_row * 128))];
                            const int32_t mul_156 = (local_vm0 * 128) * 2;
                            ub_to_gm_pad(view_303, sh_h_ub0, 1, mul_156, 0, 0, 4);
                            ev_h_valid.set();
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_417 = ub_cv_g.get(gb);
                            const Tensor<bfloat16_t, Position::UB> view_304 = ub_cv_g.get(gb);
                            const Tensor<bfloat16_t, Position::UB> slot_418 = ub_cv_g.get(gb);
                            const Tensor<bfloat16_t, Position::UB> view_305 = ub_cv_g.get(gb)[8192];
                            ascrip::vf_swiglu7_1(view_304.ptr(), view_305.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm0));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb_1 = gb + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_306 =
                                sh_ws[(((ws_base0 + s1) * 16384) + (sb_sh_row * 128))];
                            ub_to_gm_pad(view_306, sh_h_ub1, 1, mul_156, 0, 0, 4);
                            ev_h_valid.set();
                            gu_beat_0a_v_9_state = gb_1;
                        }
                        gu_beat_0a_v_10_state = (int32_t)(gu_beat_0a_v_9_state);
                        scat_step_4_state = scat_step_carry;
                    }
                    const int32_t gu_beat_0a_v_10 = (int32_t)(gu_beat_0a_v_10_state);
                    const int32_t scat_step_4 = (int32_t)(scat_step_4_state);
                    gu_beat_0a_v_15_state = gu_beat_0a_v_10;
                    scat_step_5_state = scat_step_4;
                } else {
                    const bool cmp_113 = local_vm1 > 0;
                    int32_t gu_beat_0a_v_14_state = 0;
                    if (cmp_113) {
                        int32_t gu_beat_0a_v_11_state = gu_beat_0a_v_carry_3;
                        for (int32_t s_pair_1 = 0; s_pair_1 < n_sh_pairs; s_pair_1 += 1) {
                            const int32_t gb_carry_1 = (int32_t)(gu_beat_0a_v_11_state);
                            const int32_t s0_1 = s_pair_1 * 2;
                            const int32_t s1_1 = s0_1 + 1;
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_419 = ub_cv_u.get(gb_carry_1);
                            const Tensor<bfloat16_t, Position::UB> view_307 = ub_cv_u.get(gb_carry_1);
                            const Tensor<bfloat16_t, Position::UB> slot_420 = ub_cv_u.get(gb_carry_1);
                            const Tensor<bfloat16_t, Position::UB> view_308 = ub_cv_u.get(gb_carry_1)[8192];
                            ascrip::vf_swiglu7_1(view_307.ptr(), view_308.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm1));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb_2 = gb_carry_1 + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_309 =
                                sh_ws[(((ws_base1 + s0_1) * 16384) + (sb_sh_row * 128))];
                            const int32_t mul_158 = (local_vm1 * 128) * 2;
                            ub_to_gm_pad(view_309, sh_h_ub0, 1, mul_158, 0, 0, 4);
                            ev_h_valid.set();
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_421 = ub_cv_u.get(gb_2);
                            const Tensor<bfloat16_t, Position::UB> view_310 = ub_cv_u.get(gb_2);
                            const Tensor<bfloat16_t, Position::UB> slot_422 = ub_cv_u.get(gb_2);
                            const Tensor<bfloat16_t, Position::UB> view_311 = ub_cv_u.get(gb_2)[8192];
                            ascrip::vf_swiglu7_1(view_310.ptr(), view_311.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm1));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb_3 = gb_2 + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_312 =
                                sh_ws[(((ws_base1 + s1_1) * 16384) + (sb_sh_row * 128))];
                            ub_to_gm_pad(view_312, sh_h_ub1, 1, mul_158, 0, 0, 4);
                            ev_h_valid.set();
                            gu_beat_0a_v_11_state = gb_3;
                        }
                        gu_beat_0a_v_14_state = (int32_t)(gu_beat_0a_v_11_state);
                    } else {
                        int32_t gu_beat_0a_v_13_state = gu_beat_0a_v_carry_3;
                        for (int32_t _s_sh = 0; _s_sh < n_sh_stripes; _s_sh += 1) {
                            const int32_t gu_beat_0a_v_carry_5 = (int32_t)(gu_beat_0a_v_13_state);
                            WAIT_CUBE<PIPE_S>(1);
                            VEC_READY<PIPE_V>(1);
                            gu_beat_0a_v_13_state = gu_beat_0a_v_carry_5 + 1;
                        }
                        gu_beat_0a_v_14_state = (int32_t)(gu_beat_0a_v_13_state);
                    }
                    gu_beat_0a_v_15_state = (int32_t)(gu_beat_0a_v_14_state);
                    scat_step_5_state = scat_step_carry;
                }
                const int32_t gu_beat_0a_v_15 = (int32_t)(gu_beat_0a_v_15_state);
                const int32_t scat_step_5 = (int32_t)(scat_step_5_state);
                gu_beat_0a_v_21_state = gu_beat_0a_v_15;
                scat_step_6_state = scat_step_5;
            } else {
                const int32_t m_end_1 = Min(m0_idx_1 + 2, my_sh_tiles);
                int32_t gu_beat_0a_v_20_state = gu_beat_0a_v_carry_3;
                for (int32_t m_idx_1 = m0_idx_1; m_idx_1 < m_end_1; m_idx_1 += 1) {
                    const int32_t gu_beat_0a_v_carry_6 = (int32_t)(gu_beat_0a_v_20_state);
                    const int32_t rgid_8 = (G - 1) - gid;
                    const int32_t sh_tid_7 = rgid_8 + (m_idx_1 * G);
                    const bool cmp_114 = sh_tid_7 < t0_sh;
                    int32_t vm_47_state = 0;
                    if (cmp_114) {
                        const int32_t row_start_43 = sh_tid_7 * 128;
                        vm_47_state = Min(128, M0 - row_start_43);
                    } else {
                        const bool cmp_115 = sh_tid_7 < (t0_sh + t1_sh);
                        int32_t vm_46_state = 0;
                        if (cmp_115) {
                            const int32_t local_t_14 = sh_tid_7 - t0_sh;
                            const int32_t row_start_44 = M0 + (local_t_14 * 128);
                            vm_46_state = Min(128, (M0 + M1) - row_start_44);
                        } else {
                            const int32_t local_t_15 = (sh_tid_7 - t0_sh) - t1_sh;
                            const int32_t add_196 = M0 + M1;
                            const int32_t row_start_45 = add_196 + (local_t_15 * 128);
                            vm_46_state = Min(128, (add_196 + M2) - row_start_45);
                        }
                        vm_47_state = (int32_t)(vm_46_state);
                    }
                    const int32_t vm_47 = (int32_t)(vm_47_state);
                    const int32_t local_vm = Min(64, Max(vm_47 - sb_sh_row, 0));
                    const int32_t ws_base = ((gid * M_max) + m_idx_1) * n_sh_stripes;
                    const bool cmp_116 = local_vm > 0;
                    int32_t gu_beat_0a_v_19_state = 0;
                    if (cmp_116) {
                        int32_t gu_beat_0a_v_16_state = gu_beat_0a_v_carry_6;
                        for (int32_t s_pair_2 = 0; s_pair_2 < n_sh_pairs; s_pair_2 += 1) {
                            const int32_t gb_carry_2 = (int32_t)(gu_beat_0a_v_16_state);
                            const int32_t s0_2 = s_pair_2 * 2;
                            const int32_t s1_2 = s0_2 + 1;
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_423 = ub_cv_g.get(gb_carry_2);
                            const Tensor<bfloat16_t, Position::UB> view_313 = ub_cv_g.get(gb_carry_2);
                            const Tensor<bfloat16_t, Position::UB> slot_424 = ub_cv_g.get(gb_carry_2);
                            const Tensor<bfloat16_t, Position::UB> view_314 = ub_cv_g.get(gb_carry_2)[8192];
                            ascrip::vf_swiglu7_1(view_313.ptr(), view_314.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb_4 = gb_carry_2 + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_315 =
                                sh_ws[(((ws_base + s0_2) * 16384) + (sb_sh_row * 128))];
                            const int32_t mul_160 = (local_vm * 128) * 2;
                            ub_to_gm_pad(view_315, sh_h_ub0, 1, mul_160, 0, 0, 4);
                            ev_h_valid.set();
                            WAIT_CUBE<PIPE_S>(1);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_425 = ub_cv_g.get(gb_4);
                            const Tensor<bfloat16_t, Position::UB> view_316 = ub_cv_g.get(gb_4);
                            const Tensor<bfloat16_t, Position::UB> slot_426 = ub_cv_g.get(gb_4);
                            const Tensor<bfloat16_t, Position::UB> view_317 = ub_cv_g.get(gb_4)[8192];
                            ascrip::vf_swiglu7_1(view_316.ptr(), view_317.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm));
                            ev_h_ready.set();
                            VEC_READY<PIPE_V>(1);
                            const int32_t gb_5 = gb_4 + 1;
                            ev_h_ready.wait();
                            const GMTensor<bfloat16_t> view_318 =
                                sh_ws[(((ws_base + s1_2) * 16384) + (sb_sh_row * 128))];
                            ub_to_gm_pad(view_318, sh_h_ub1, 1, mul_160, 0, 0, 4);
                            ev_h_valid.set();
                            gu_beat_0a_v_16_state = gb_5;
                        }
                        gu_beat_0a_v_19_state = (int32_t)(gu_beat_0a_v_16_state);
                    } else {
                        int32_t gu_beat_0a_v_18_state = gu_beat_0a_v_carry_6;
                        for (int32_t _s_sh_1 = 0; _s_sh_1 < n_sh_stripes; _s_sh_1 += 1) {
                            const int32_t gu_beat_0a_v_carry_7 = (int32_t)(gu_beat_0a_v_18_state);
                            WAIT_CUBE<PIPE_S>(1);
                            VEC_READY<PIPE_V>(1);
                            gu_beat_0a_v_18_state = gu_beat_0a_v_carry_7 + 1;
                        }
                        gu_beat_0a_v_19_state = (int32_t)(gu_beat_0a_v_18_state);
                    }
                    gu_beat_0a_v_20_state = (int32_t)(gu_beat_0a_v_19_state);
                }
                gu_beat_0a_v_21_state = (int32_t)(gu_beat_0a_v_20_state);
                scat_step_6_state = scat_step_carry;
            }
            const int32_t gu_beat_0a_v_21 = (int32_t)(gu_beat_0a_v_21_state);
            const int32_t scat_step_6 = (int32_t)(scat_step_6_state);
            gu_beat_0a_v_22_state = gu_beat_0a_v_21;
            scat_step_7_state = scat_step_6;
        }
        scat_step_8_state = (int32_t)(scat_step_7_state);
    } else {
        scat_step_8_state = 0;
    }
    const int32_t scat_step_8 = (int32_t)(scat_step_8_state);
    const int32_t rem_scat = Max(0, total_scat_steps - scat_step_8);
    int32_t scat_step_10_state = scat_step_8;
    for (int32_t _rs = 0; _rs < rem_scat; _rs += 1) {
        const int32_t scat_step_carry_2 = (int32_t)(scat_step_10_state);
        if (scat_step_carry_2 == 0) {
            simt::launch<ascrip::simt_bf16_route_sched>(256, expert_counts.ptr(), expert_offsets.ptr(),
                tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h),
                (int32_t)(Eh_pad), (int32_t)(T_cap));
        } else {
            const int32_t s_idx_1 = scat_step_carry_2 - 1;
            const int32_t idiv_186 = s_idx_1 / n_scat_sl_2;
            const int32_t idiv_187 = s_idx_1 % n_scat_sl_2;
            const bool idiv_188 = idiv_187 != 0;
            const bool idiv_189 = s_idx_1 < 0;
            const bool idiv_191 = idiv_189 != false;
            const bool idiv_192 = idiv_188 && idiv_191;
            const int32_t idiv_193 = (idiv_192) ? (1) : (0);
            const int32_t h_s_1 = idiv_186 - idiv_193;
            const int32_t sl_s_1 = s_idx_1 - (h_s_1 * n_scat_sl_2);
            const int32_t i_lo_s_1 = Min(sl_s_1 * scat_sz, n_route_elems);
            const int32_t i_hi_s_1 = Min(i_lo_s_1 + scat_sz, n_route_elems);
            const bool cmp_118 = sl_s_1 == 0;
            int32_t is_first_s_5_state = 0;
            if (cmp_118) {
                is_first_s_5_state = 1;
            } else {
                is_first_s_5_state = 0;
            }
            const int32_t is_first_s_5 = (int32_t)(is_first_s_5_state);
            const int32_t sub_205 = n_scat_sl_2 + -1;
            const bool cmp_119 = sl_s_1 == sub_205;
            int32_t is_last_s_5_state = 0;
            if (cmp_119) {
                is_last_s_5_state = 1;
            } else {
                is_last_s_5_state = 0;
            }
            const int32_t is_last_s_5 = (int32_t)(is_last_s_5_state);
            if (i_lo_s_1 < i_hi_s_1) {
                simt::launch<ascrip::simt_bf16_route_scatter_slice>(256, topk_indices.ptr(), core_base.ptr(),
                    expert_offsets.ptr(), row_to_sorted_pos.ptr(), sorted_token_row.ptr(), route_ub.ptr(),
                    (int32_t)(vid), (int32_t)(V), (int32_t)(h_s_1), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                    (int32_t)(S_topk), (int32_t)(S_pad_topk), (int32_t)(r_s_lo), (int32_t)(i_lo_s_1),
                    (int32_t)(i_hi_s_1), (int32_t)(is_first_s_5), (int32_t)(is_last_s_5), (int32_t)(VH),
                    (int32_t)(N_cap));
            }
        }
        scat_step_10_state = scat_step_carry_2 + 1;
    }
    PipeBarrier<PIPE_ALL>();
    ALLVEC_READY<PIPE_MTE3>(5);
    ALLVEC_WAIT<PIPE_S>(5);
    DataCacheCleanAndInvalid(
        tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);
    VEC_READY<PIPE_MTE3>(6);
    const int32_t idiv_194 = S / V;
    const int32_t idiv_195 = S % V;
    const bool idiv_196 = idiv_195 != 0;
    const bool idiv_198 = V < 0;
    const bool idiv_199 = false == idiv_198;
    const bool idiv_200 = idiv_196 && idiv_199;
    const int32_t idiv_201 = (idiv_200) ? (1) : (0);
    const int32_t tokens_per_core = idiv_194 + idiv_201;
    const int32_t s_lo = Min(vid * tokens_per_core, S);
    const int32_t s_hi = Min((vid + 1) * tokens_per_core, S);
    const int32_t my_tokens = Max(0, s_hi - s_lo);
    const int32_t total_tiles = meta_out.load(0);
    const int32_t rem_tiles = Max(0, total_tiles - gid);
    const int32_t idiv_202 = rem_tiles / G;
    const int32_t idiv_203 = rem_tiles % G;
    const bool idiv_204 = idiv_203 != 0;
    const bool idiv_205 = rem_tiles < 0;
    const bool idiv_206 = G < 0;
    const bool idiv_207 = idiv_205 == idiv_206;
    const bool idiv_208 = idiv_204 && idiv_207;
    const int32_t idiv_209 = (idiv_208) ? (1) : (0);
    const int32_t n_my_tiles = idiv_202 + idiv_209;
    const bool cmp_121 = n_my_tiles > 0;
    int32_t gu_ub_slot_7_state = 0;
    int32_t h_ub_slot_16_state = 0;
    int32_t u_head_8_state = 0;
    int32_t u_s_7_state = 0;
    if (cmp_121) {
        const int32_t add_206 = n_my_tiles + 2;
        int32_t g_slot_5_state = 0;
        int32_t gu_beat_6_state = 0;
        int32_t gu_ub_slot_6_state = 0;
        int32_t h_ub_slot_15_state = 0;
        int32_t head_ready_upto_9_state = 0;
        int32_t max_marked_head_3_state = 0;
        int32_t u_head_7_state = 0;
        int32_t u_s_6_state = s_lo;
        int32_t win_head_6_state = -1;
        int32_t win_s0_6_state = 0;
        for (int32_t step = 0; step < add_206; step += 1) {
            const int32_t g_slot_carry = (int32_t)(g_slot_5_state);
            const int32_t gu_beat_carry = (int32_t)(gu_beat_6_state);
            const int32_t gu_ub_slot_carry = (int32_t)(gu_ub_slot_6_state);
            const int32_t h_ub_slot_carry = (int32_t)(h_ub_slot_15_state);
            const int32_t head_ready_upto_carry = (int32_t)(head_ready_upto_9_state);
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state);
            const int32_t u_head_carry = (int32_t)(u_head_7_state);
            const int32_t u_s_carry = (int32_t)(u_s_6_state);
            const int32_t win_head_carry = (int32_t)(win_head_6_state);
            const int32_t win_s0_carry = (int32_t)(win_s0_6_state);
            const bool cmp_122 = step < n_my_tiles;
            int32_t g_slot_4_state = 0;
            if (cmp_122) {
                const int32_t tid_g = gid + (step * G);
                const int32_t m0_g = tile_sched.load((tid_g * 4) + 2);
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3);
                const int32_t local_vm_g = Min(128, Max(vm_g - sb_row, 0));
                const int32_t x_row_base_w = ((gid * 2) + (step & 1)) * 256;
                WAIT_CUBE<PIPE_S>(0);
                const bool cmp_123 = local_vm_g > 0;
                int32_t g_slot_3_state = 0;
                if (cmp_123) {
                    const GMTensor<int32_t> view_319 = sorted_token_row[(m0_g + sb_row)];
                    gm_to_ub_pad(ub_idx, view_319, 1, local_vm_g * 4, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                    ev_work_v2m2.set();
                    ev_work_v2m2.wait();
                    const int32_t idiv_210 = local_vm_g / 32;
                    const int32_t idiv_211 = local_vm_g % 32;
                    const bool idiv_212 = idiv_211 != 0;
                    const bool idiv_213 = local_vm_g < 0;
                    const bool idiv_215 = idiv_213 == false;
                    const bool idiv_216 = idiv_212 && idiv_215;
                    const int32_t idiv_217 = (idiv_216) ? (1) : (0);
                    const int32_t n_rc_g = idiv_210 + idiv_217;
                    int32_t g_slot_2_state = g_slot_carry;
                    for (int32_t r_c = 0; r_c < n_rc_g; r_c += 1) {
                        const int32_t g_slot_carry_1 = (int32_t)(g_slot_2_state);
                        const int32_t rc_lo = r_c * 32;
                        const int32_t rc_n = Min(32, local_vm_g - rc_lo);
                        const int32_t idiv_218 = rc_n / 4;
                        const int32_t idiv_219 = rc_n % 4;
                        const bool idiv_220 = idiv_219 != 0;
                        const bool idiv_221 = rc_n < 0;
                        const bool idiv_223 = idiv_221 != false;
                        const bool idiv_224 = idiv_220 && idiv_223;
                        const int32_t idiv_225 = (idiv_224) ? (1) : (0);
                        const int32_t n_q = idiv_218 - idiv_225;
                        const Tensor<bfloat16_t, Position::UB> g_win = ub_work.get(g_slot_carry_1);
                        ev_g_valid.wait();
                        for (int32_t q_i = 0; q_i < n_q; q_i += 1) {
                            const int32_t r0 = q_i * 4;
                            const int64_t t0 = (int64_t)(ub_idx.load(rc_lo + r0));
                            const int64_t t1 = (int64_t)(ub_idx.load((rc_lo + r0) + 1));
                            const int64_t t2 = (int64_t)(ub_idx.load((rc_lo + r0) + 2));
                            const int64_t t3 = (int64_t)(ub_idx.load((rc_lo + r0) + 3));
                            const Tensor<bfloat16_t, Position::UB> view_320 = ub_work.get(g_slot_carry_1)[(r0 * 512)];
                            const GMTensor<bfloat16_t> view_321 = x_flat[(t0 * 512)];
                            gm_to_ub_pad(view_320, view_321, 1, 1024, 0, 0);
                            const Tensor<bfloat16_t, Position::UB> view_322 =
                                ub_work.get(g_slot_carry_1)[((r0 + 1) * 512)];
                            const GMTensor<bfloat16_t> view_323 = x_flat[(t1 * 512)];
                            gm_to_ub_pad(view_322, view_323, 1, 1024, 0, 0);
                            const Tensor<bfloat16_t, Position::UB> view_324 =
                                ub_work.get(g_slot_carry_1)[((r0 + 2) * 512)];
                            const GMTensor<bfloat16_t> view_325 = x_flat[(t2 * 512)];
                            gm_to_ub_pad(view_324, view_325, 1, 1024, 0, 0);
                            const Tensor<bfloat16_t, Position::UB> view_326 =
                                ub_work.get(g_slot_carry_1)[((r0 + 3) * 512)];
                            const GMTensor<bfloat16_t> view_327 = x_flat[(t3 * 512)];
                            gm_to_ub_pad(view_326, view_327, 1, 1024, 0, 0);
                        }
                        const int32_t q_base = n_q * 4;
                        const int32_t rem_r = rc_n & 3;
                        for (int32_t r_rem = 0; r_rem < rem_r; r_rem += 1) {
                            const int32_t r_i = q_base + r_rem;
                            const int64_t tok_row = (int64_t)(ub_idx.load(rc_lo + r_i));
                            const Tensor<bfloat16_t, Position::UB> view_328 = ub_work.get(g_slot_carry_1)[(r_i * 512)];
                            const GMTensor<bfloat16_t> view_329 = x_flat[(tok_row * 512)];
                            gm_to_ub_pad(view_328, view_329, 1, 1024, 0, 0);
                        }
                        ev_g_ready.set();
                        ev_g_ready.wait();
                        const GMTensor<bfloat16_t> view_330 = x_ws[(((x_row_base_w + sb_row) + rc_lo) * 512)];
                        const Tensor<bfloat16_t, Position::UB> view_331 = ub_work.get(g_slot_carry_1);
                        ub_to_gm_pad(view_330, view_331, 1, (rc_n * 512) * 2, 0, 0);
                        ev_g_valid.set();
                        g_slot_2_state = g_slot_carry_1 + 1;
                    }
                    const int32_t g_slot_2 = (int32_t)(g_slot_2_state);
                    ev_work_m32m2.set();
                    ev_work_m32m2.wait();
                    ev_idx_s2m2.set();
                    ev_idx_s2m2.wait();
                    g_slot_3_state = g_slot_2;
                } else {
                    g_slot_3_state = g_slot_carry;
                }
                const int32_t g_slot_3 = (int32_t)(g_slot_3_state);
                VEC_READY<PIPE_MTE3>(0);
                g_slot_4_state = g_slot_3;
            } else {
                g_slot_4_state = g_slot_carry;
            }
            const int32_t g_slot_4 = (int32_t)(g_slot_4_state);
            const bool cmp_124 = step >= 3;
            int32_t max_marked_head_2_state = 0;
            if (cmp_124) {
                const int32_t tid_prev = gid + (((step - 1) - 2) * G);
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1);
                const int32_t max_marked_head_1 = Max(max_marked_head_carry, h_prev);
                WAIT_CUBE<PIPE_S>(3);
                if (sb == 0) {
                    SetAtomicOpAdd();
                    const GMTensor<float> view_332 = head_done[(h_prev * 16)];
                    const Tensor<float, Position::UB> view_333 = ones_f32_ub;
                    SetAtomicType<float>();
                    ub_to_gm_pad(view_332, view_333, 1, 4, 0, 0);
                    SetAtomicNone();
                }
                max_marked_head_2_state = max_marked_head_1;
            } else {
                max_marked_head_2_state = max_marked_head_carry;
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state);
            const bool cmp_126 = step >= 1;
            int32_t gu_beat_5_state = 0;
            int32_t h_ub_slot_9_state = 0;
            if (cmp_126) {
                const bool cmp_127 = step < (n_my_tiles + 1);
                int32_t gu_beat_4_state = 0;
                int32_t h_ub_slot_8_state = 0;
                if (cmp_127) {
                    const int32_t tid = gid + ((step - 1) * G);
                    const int32_t flat_e = tile_sched.load(tid * 4);
                    const int32_t vm_48 = tile_sched.load((tid * 4) + 3);
                    const int32_t local_vm_1 = Min(128, Max(vm_48 - sb_row, 0));
                    const int32_t idiv_226 = local_vm_1 / 32;
                    const int32_t idiv_227 = local_vm_1 % 32;
                    const bool idiv_228 = idiv_227 != 0;
                    const bool idiv_229 = local_vm_1 < 0;
                    const bool idiv_231 = idiv_229 == false;
                    const bool idiv_232 = idiv_228 && idiv_231;
                    const int32_t idiv_233 = (idiv_232) ? (1) : (0);
                    const int32_t n_rc_cur = idiv_226 + idiv_233;
                    const int32_t h_row_base_w = ((gid * 2) + ((step - 1) & 1)) * (n_exp_chunks * 256);
                    WAIT_CUBE<PIPE_S>(2);
                    const int32_t sub_230 = n_exp_chunks + -1;
                    int32_t gu_beat_2_state = gu_beat_carry;
                    int32_t h_ub_slot_4_state = h_ub_slot_carry;
                    for (int32_t j = 0; j < sub_230; j += 1) {
                        const int32_t gu_beat_carry_1 = (int32_t)(gu_beat_2_state);
                        const int32_t h_ub_slot_carry_1 = (int32_t)(h_ub_slot_4_state);
                        WAIT_CUBE<PIPE_S>(1);
                        const bool cmp_129 = local_vm_1 > 0;
                        int32_t h_ub_slot_3_state = 0;
                        if (cmp_129) {
                            int32_t h_ub_slot_2_state = h_ub_slot_carry_1;
                            for (int32_t r_c_1 = 0; r_c_1 < n_rc_cur; r_c_1 += 1) {
                                const int32_t h_ub_slot_carry_2 = (int32_t)(h_ub_slot_2_state);
                                const int32_t rc_lo_1 = r_c_1 * 32;
                                const int32_t rc_n_1 = Min(32, local_vm_1 - rc_lo_1);
                                ev_h_valid.wait();
                                const Tensor<bfloat16_t, Position::UB> slot_551 = ub_cv_g.get(gu_beat_carry_1);
                                const Tensor<bfloat16_t, Position::UB> slot_552 = ub_cv_u.get(gu_beat_carry_1);
                                const Tensor<bfloat16_t, Position::UB> slot_553 = ub_h_bf16.get(h_ub_slot_carry_2);
                                ascrip::vf_swiglu7_slice(slot_551.ptr(), slot_552.ptr(), slot_553.ptr(),
                                    (int32_t)(rc_lo_1), (int32_t)(rc_n_1));
                                ev_h_ready.set();
                                ev_h_ready.wait();
                                const int32_t h_row = ((j * 256) + sb_row) + rc_lo_1;
                                const GMTensor<bfloat16_t> view_406 = h_ws[((h_row_base_w + h_row) * 128)];
                                const Tensor<bfloat16_t, Position::UB> slot_554 = ub_h_bf16.get(h_ub_slot_carry_2);
                                ub_to_gm_pad(view_406, slot_554, 1, (rc_n_1 * 128) * 2, 0, 0);
                                ev_h_valid.set();
                                h_ub_slot_2_state = h_ub_slot_carry_2 + 1;
                            }
                            h_ub_slot_3_state = (int32_t)(h_ub_slot_2_state);
                        } else {
                            h_ub_slot_3_state = h_ub_slot_carry_1;
                        }
                        const int32_t h_ub_slot_3 = (int32_t)(h_ub_slot_3_state);
                        VEC_READY<PIPE_V>(1);
                        gu_beat_2_state = gu_beat_carry_1 + 1;
                        h_ub_slot_4_state = h_ub_slot_3;
                    }
                    const int32_t gu_beat_2 = (int32_t)(gu_beat_2_state);
                    const int32_t h_ub_slot_4 = (int32_t)(h_ub_slot_4_state);
                    const int32_t j_last = n_exp_chunks + -1;
                    WAIT_CUBE<PIPE_S>(1);
                    const bool cmp_131 = local_vm_1 > 0;
                    int32_t h_ub_slot_7_state = 0;
                    if (cmp_131) {
                        int32_t h_ub_slot_6_state = h_ub_slot_4;
                        for (int32_t r_c_2 = 0; r_c_2 < n_rc_cur; r_c_2 += 1) {
                            const int32_t h_ub_slot_carry_3 = (int32_t)(h_ub_slot_6_state);
                            const int32_t rc_lo_2 = r_c_2 * 32;
                            const int32_t rc_n_2 = Min(32, local_vm_1 - rc_lo_2);
                            ev_h_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_676 = ub_cv_g.get(gu_beat_2);
                            const Tensor<bfloat16_t, Position::UB> slot_677 = ub_cv_u.get(gu_beat_2);
                            const Tensor<bfloat16_t, Position::UB> slot_678 = ub_h_bf16.get(h_ub_slot_carry_3);
                            ascrip::vf_swiglu7_slice(
                                slot_676.ptr(), slot_677.ptr(), slot_678.ptr(), (int32_t)(rc_lo_2), (int32_t)(rc_n_2));
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const int32_t h_row_1 = ((j_last * 256) + sb_row) + rc_lo_2;
                            const GMTensor<bfloat16_t> view_455 = h_ws[((h_row_base_w + h_row_1) * 128)];
                            const Tensor<bfloat16_t, Position::UB> slot_679 = ub_h_bf16.get(h_ub_slot_carry_3);
                            ub_to_gm_pad(view_455, slot_679, 1, (rc_n_2 * 128) * 2, 0, 0);
                            ev_h_valid.set();
                            h_ub_slot_6_state = h_ub_slot_carry_3 + 1;
                        }
                        h_ub_slot_7_state = (int32_t)(h_ub_slot_6_state);
                    } else {
                        h_ub_slot_7_state = h_ub_slot_4;
                    }
                    const int32_t h_ub_slot_7 = (int32_t)(h_ub_slot_7_state);
                    VEC_READY<PIPE_V>(1);
                    const int32_t gu_beat_3 = gu_beat_2 + 1;
                    VEC_READY<PIPE_MTE3>(2);
                    gu_beat_4_state = gu_beat_3;
                    h_ub_slot_8_state = h_ub_slot_7;
                } else {
                    gu_beat_4_state = gu_beat_carry;
                    h_ub_slot_8_state = h_ub_slot_carry;
                }
                const int32_t gu_beat_4 = (int32_t)(gu_beat_4_state);
                const int32_t h_ub_slot_8 = (int32_t)(h_ub_slot_8_state);
                gu_beat_5_state = gu_beat_4;
                h_ub_slot_9_state = h_ub_slot_8;
            } else {
                gu_beat_5_state = gu_beat_carry;
                h_ub_slot_9_state = h_ub_slot_carry;
            }
            const int32_t gu_beat_5 = (int32_t)(gu_beat_5_state);
            const int32_t h_ub_slot_9 = (int32_t)(h_ub_slot_9_state);
            const bool cmp_132 = my_tokens > 0;
            int32_t gu_ub_slot_5_state = 0;
            int32_t h_ub_slot_14_state = 0;
            int32_t head_ready_upto_8_state = 0;
            int32_t u_head_6_state = 0;
            int32_t u_s_5_state = 0;
            int32_t win_head_5_state = 0;
            int32_t win_s0_5_state = 0;
            if (cmp_132) {
                const bool cmp_133 = u_head_carry < H;
                int32_t gu_ub_slot_4_state = 0;
                int32_t h_ub_slot_13_state = 0;
                int32_t head_ready_upto_7_state = 0;
                int32_t u_head_5_state = 0;
                int32_t u_s_4_state = 0;
                int32_t win_head_4_state = 0;
                int32_t win_s0_4_state = 0;
                if (cmp_133) {
                    const bool cmp_134 = u_head_carry >= head_ready_upto_carry;
                    int32_t head_ready_upto_6_state = 0;
                    if (cmp_134) {
                        const int32_t expected_h_tiles = meta_out.load(3 + u_head_carry);
                        const bool cmp_135 = expected_h_tiles == 0;
                        int32_t head_ready_upto_5_state = 0;
                        if (cmp_135) {
                            head_ready_upto_5_state = u_head_carry + 1;
                        } else {
                            const bool cmp_136 = max_marked_head_2 > u_head_carry;
                            int32_t head_ready_upto_4_state = 0;
                            if (cmp_136) {
                                const GMTensor<float> view_456 = head_done[(u_head_carry * 16)];
                                gm_to_ub_pad(poll_f32_ub, view_456, 1, 32, 0, 0);
                                ev_idx_ready.set();
                                ev_idx_ready.wait();
                                const float done_h_tiles = poll_f32_ub.load(0);
                                ev_idx_s2m2.set();
                                ev_idx_s2m2.wait();
                                const bool cmp_137 = done_h_tiles == (float)(expected_h_tiles);
                                int32_t head_ready_upto_3_state = 0;
                                if (cmp_137) {
                                    head_ready_upto_3_state = u_head_carry + 1;
                                } else {
                                    head_ready_upto_3_state = head_ready_upto_carry;
                                }
                                head_ready_upto_4_state = (int32_t)(head_ready_upto_3_state);
                            } else {
                                head_ready_upto_4_state = head_ready_upto_carry;
                            }
                            head_ready_upto_5_state = (int32_t)(head_ready_upto_4_state);
                        }
                        head_ready_upto_6_state = (int32_t)(head_ready_upto_5_state);
                    } else {
                        head_ready_upto_6_state = head_ready_upto_carry;
                    }
                    const int32_t head_ready_upto_6 = (int32_t)(head_ready_upto_6_state);
                    int32_t gu_ub_slot_3_state = gu_ub_slot_carry;
                    int32_t h_ub_slot_12_state = h_ub_slot_9;
                    int32_t u_head_4_state = u_head_carry;
                    int32_t u_s_3_state = u_s_carry;
                    int32_t win_head_3_state = win_head_carry;
                    int32_t win_s0_3_state = win_s0_carry;
                    for (int32_t _q = 0; _q < 5; _q += 1) {
                        const int32_t gu_ub_slot_carry_1 = (int32_t)(gu_ub_slot_3_state);
                        const int32_t h_ub_slot_carry_4 = (int32_t)(h_ub_slot_12_state);
                        const int32_t u_head_carry_1 = (int32_t)(u_head_4_state);
                        const int32_t u_s_carry_1 = (int32_t)(u_s_3_state);
                        const int32_t win_head_carry_1 = (int32_t)(win_head_3_state);
                        const int32_t win_s0_carry_1 = (int32_t)(win_s0_3_state);
                        const bool cmp_138 = u_head_carry_1 < head_ready_upto_6;
                        int32_t gu_ub_slot_2_state = 0;
                        int32_t h_ub_slot_11_state = 0;
                        int32_t u_head_3_state = 0;
                        int32_t u_s_2_state = 0;
                        int32_t win_head_2_state = 0;
                        int32_t win_s0_2_state = 0;
                        if (cmp_138) {
                            const bool cmp_139 = win_head_carry_1 != u_head_carry_1;
                            bool choice_9_state = false;
                            if (cmp_139) {
                                choice_9_state = true;
                            } else {
                                choice_9_state = u_s_carry_1 >= (win_s0_carry_1 + 64);
                            }
                            const bool choice_9 = (bool)(choice_9_state);
                            int32_t win_head_1_state = 0;
                            int32_t win_s0_1_state = 0;
                            if (choice_9) {
                                if (win_head_carry_1 >= 0) {
                                    ev_idx_s2m2.set();
                                    ev_idx_s2m2.wait();
                                    ev_work_v2m2.set();
                                    ev_work_v2m2.wait();
                                }
                                const int32_t b_tok = Min(64, s_hi - u_s_carry_1);
                                const int32_t b_meta = b_tok * 8;
                                const int32_t mul_83 = u_s_carry_1 * 8;
                                const int32_t add_274 = mul_83 + b_meta;
                                const GMTensor<int32_t> view_457 =
                                    row_to_sorted_pos[((u_head_carry_1 * S_pad_topk) + mul_83)];
                                const int32_t mul_166 = b_meta * 4;
                                gm_to_ub_pad(r2s_win_ub, view_457, 1, mul_166, 0, 0);
                                const GMTensor<float> view_458 = topk_probs[((u_head_carry_1 * S_topk) + mul_83)];
                                gm_to_ub_pad(prob_win_ub, view_458, 1, mul_166, 0, 0);
                                ev_idx_ready.set();
                                ev_idx_ready.wait();
                                win_head_1_state = u_head_carry_1;
                                win_s0_1_state = u_s_carry_1;
                            } else {
                                win_head_1_state = win_head_carry_1;
                                win_s0_1_state = win_s0_carry_1;
                            }
                            const int32_t win_head_1 = (int32_t)(win_head_1_state);
                            const int32_t win_s0_1 = (int32_t)(win_s0_1_state);
                            const int32_t chunk = Min(4, s_hi - u_s_carry_1);
                            const int32_t sub_256 = u_s_carry_1 - win_s0_1;
                            const int32_t idiv_234 = sub_256 / 4;
                            const int32_t idiv_235 = sub_256 % 4;
                            const bool idiv_236 = idiv_235 != 0;
                            const bool idiv_237 = sub_256 < 0;
                            const bool idiv_239 = idiv_237 != false;
                            const bool idiv_240 = idiv_236 && idiv_239;
                            const int32_t idiv_241 = (idiv_240) ? (1) : (0);
                            const int32_t div_1 = idiv_234 - idiv_241;
                            const int32_t c_win = div_1 & 15;
                            const int32_t m_base = sub_256 * 8;
                            const int32_t h_col_off = u_head_carry_1 * 512;
                            ev_gu_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_680 = ub_work.get(gu_ub_slot_carry_1);
                            for (int32_t t_i = 0; t_i < chunk; t_i += 1) {
                                const int32_t mul_87 = t_i * 8;
                                const int32_t mb = m_base + mul_87;
                                for (int32_t k_i = 0; k_i < 8; k_i += 1) {
                                    const int64_t pos_k = (int64_t)(r2s_win_ub.load(mb + k_i));
                                    if (pos_k >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_459 =
                                            ub_work.get(gu_ub_slot_carry_1)[((mul_87 + k_i) * 512)];
                                        const GMTensor<bfloat16_t> view_460 = sorted_output[(pos_k * 512)];
                                        gm_to_ub_pad(view_459, view_460, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const Tensor<bfloat16_t, Position::UB> slot_681 = ub_work.get(gu_ub_slot_carry_1);
                            const Tensor<float, Position::UB> view_461 = prob_win_ub[(c_win * 32)];
                            const Tensor<int32_t, Position::UB> view_462 = r2s_win_ub[(c_win * 32)];
                            const Tensor<bfloat16_t, Position::UB> slot_682 = ub_h_bf16.get(h_ub_slot_carry_4);
                            const Tensor<bfloat16_t, Position::UB> view_463 = ub_h_bf16.get(h_ub_slot_carry_4);
                            const Tensor<bfloat16_t, Position::UB> out_slot = ub_h_bf16.get(h_ub_slot_carry_4);
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_unpermute_4x8_512(
                                slot_681.ptr(), view_461.ptr(), view_462.ptr(), out_slot.ptr(), (int32_t)(chunk));
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const int64_t s64 = (int64_t)(u_s_carry_1);
                            const GMTensor<bfloat16_t> view_464 = out_routed[((s64 * H_dhead) + h_col_off)];
                            const int32_t sub_262 = H_dhead + -512;
                            ub_to_gm_pad(view_464, out_slot, chunk, 1024, 0, sub_262 * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_ub_slot_10 = h_ub_slot_carry_4 + 1;
                            const int32_t gu_ub_slot_1 = gu_ub_slot_carry_1 + 1;
                            const int32_t u_s = u_s_carry_1 + chunk;
                            const bool cmp_143 = u_s >= s_hi;
                            int32_t u_head_2_state = 0;
                            int32_t u_s_1_state = 0;
                            if (cmp_143) {
                                u_head_2_state = u_head_carry_1 + 1;
                                u_s_1_state = s_lo;
                            } else {
                                u_head_2_state = u_head_carry_1;
                                u_s_1_state = u_s;
                            }
                            const int32_t u_head_2 = (int32_t)(u_head_2_state);
                            const int32_t u_s_1 = (int32_t)(u_s_1_state);
                            gu_ub_slot_2_state = gu_ub_slot_1;
                            h_ub_slot_11_state = h_ub_slot_10;
                            u_head_3_state = u_head_2;
                            u_s_2_state = u_s_1;
                            win_head_2_state = win_head_1;
                            win_s0_2_state = win_s0_1;
                        } else {
                            gu_ub_slot_2_state = gu_ub_slot_carry_1;
                            h_ub_slot_11_state = h_ub_slot_carry_4;
                            u_head_3_state = u_head_carry_1;
                            u_s_2_state = u_s_carry_1;
                            win_head_2_state = win_head_carry_1;
                            win_s0_2_state = win_s0_carry_1;
                        }
                        const int32_t gu_ub_slot_2 = (int32_t)(gu_ub_slot_2_state);
                        const int32_t h_ub_slot_11 = (int32_t)(h_ub_slot_11_state);
                        const int32_t u_head_3 = (int32_t)(u_head_3_state);
                        const int32_t u_s_2 = (int32_t)(u_s_2_state);
                        const int32_t win_head_2 = (int32_t)(win_head_2_state);
                        const int32_t win_s0_2 = (int32_t)(win_s0_2_state);
                        gu_ub_slot_3_state = gu_ub_slot_2;
                        h_ub_slot_12_state = h_ub_slot_11;
                        u_head_4_state = u_head_3;
                        u_s_3_state = u_s_2;
                        win_head_3_state = win_head_2;
                        win_s0_3_state = win_s0_2;
                    }
                    const int32_t gu_ub_slot_3 = (int32_t)(gu_ub_slot_3_state);
                    const int32_t h_ub_slot_12 = (int32_t)(h_ub_slot_12_state);
                    const int32_t u_head_4 = (int32_t)(u_head_4_state);
                    const int32_t u_s_3 = (int32_t)(u_s_3_state);
                    const int32_t win_head_3 = (int32_t)(win_head_3_state);
                    const int32_t win_s0_3 = (int32_t)(win_s0_3_state);
                    gu_ub_slot_4_state = gu_ub_slot_3;
                    h_ub_slot_13_state = h_ub_slot_12;
                    head_ready_upto_7_state = head_ready_upto_6;
                    u_head_5_state = u_head_4;
                    u_s_4_state = u_s_3;
                    win_head_4_state = win_head_3;
                    win_s0_4_state = win_s0_3;
                } else {
                    gu_ub_slot_4_state = gu_ub_slot_carry;
                    h_ub_slot_13_state = h_ub_slot_9;
                    head_ready_upto_7_state = head_ready_upto_carry;
                    u_head_5_state = u_head_carry;
                    u_s_4_state = u_s_carry;
                    win_head_4_state = win_head_carry;
                    win_s0_4_state = win_s0_carry;
                }
                const int32_t gu_ub_slot_4 = (int32_t)(gu_ub_slot_4_state);
                const int32_t h_ub_slot_13 = (int32_t)(h_ub_slot_13_state);
                const int32_t head_ready_upto_7 = (int32_t)(head_ready_upto_7_state);
                const int32_t u_head_5 = (int32_t)(u_head_5_state);
                const int32_t u_s_4 = (int32_t)(u_s_4_state);
                const int32_t win_head_4 = (int32_t)(win_head_4_state);
                const int32_t win_s0_4 = (int32_t)(win_s0_4_state);
                gu_ub_slot_5_state = gu_ub_slot_4;
                h_ub_slot_14_state = h_ub_slot_13;
                head_ready_upto_8_state = head_ready_upto_7;
                u_head_6_state = u_head_5;
                u_s_5_state = u_s_4;
                win_head_5_state = win_head_4;
                win_s0_5_state = win_s0_4;
            } else {
                gu_ub_slot_5_state = gu_ub_slot_carry;
                h_ub_slot_14_state = h_ub_slot_9;
                head_ready_upto_8_state = head_ready_upto_carry;
                u_head_6_state = u_head_carry;
                u_s_5_state = u_s_carry;
                win_head_5_state = win_head_carry;
                win_s0_5_state = win_s0_carry;
            }
            const int32_t gu_ub_slot_5 = (int32_t)(gu_ub_slot_5_state);
            const int32_t h_ub_slot_14 = (int32_t)(h_ub_slot_14_state);
            const int32_t head_ready_upto_8 = (int32_t)(head_ready_upto_8_state);
            const int32_t u_head_6 = (int32_t)(u_head_6_state);
            const int32_t u_s_5 = (int32_t)(u_s_5_state);
            const int32_t win_head_5 = (int32_t)(win_head_5_state);
            const int32_t win_s0_5 = (int32_t)(win_s0_5_state);
            g_slot_5_state = g_slot_4;
            gu_beat_6_state = gu_beat_5;
            gu_ub_slot_6_state = gu_ub_slot_5;
            h_ub_slot_15_state = h_ub_slot_14;
            head_ready_upto_9_state = head_ready_upto_8;
            max_marked_head_3_state = max_marked_head_2;
            u_head_7_state = u_head_6;
            u_s_6_state = u_s_5;
            win_head_6_state = win_head_5;
            win_s0_6_state = win_s0_5;
        }
        const int32_t gu_ub_slot_6 = (int32_t)(gu_ub_slot_6_state);
        const int32_t h_ub_slot_15 = (int32_t)(h_ub_slot_15_state);
        const int32_t u_head_7 = (int32_t)(u_head_7_state);
        const int32_t u_s_6 = (int32_t)(u_s_6_state);
        const int32_t tid_last = gid + ((n_my_tiles - 1) * G);
        WAIT_CUBE<PIPE_S>(3);
        const int32_t h_last = tile_sched.load((tid_last * 4) + 1);
        if (sb == 0) {
            SetAtomicOpAdd();
            const GMTensor<float> view_511 = head_done[(h_last * 16)];
            const Tensor<float, Position::UB> view_512 = ones_f32_ub;
            SetAtomicType<float>();
            ub_to_gm_pad(view_511, view_512, 1, 4, 0, 0);
            SetAtomicNone();
        }
        gu_ub_slot_7_state = gu_ub_slot_6;
        h_ub_slot_16_state = h_ub_slot_15;
        u_head_8_state = u_head_7;
        u_s_7_state = u_s_6;
    } else {
        gu_ub_slot_7_state = 0;
        h_ub_slot_16_state = 0;
        u_head_8_state = 0;
        u_s_7_state = s_lo;
    }
    const int32_t gu_ub_slot_7 = (int32_t)(gu_ub_slot_7_state);
    const int32_t h_ub_slot_16 = (int32_t)(h_ub_slot_16_state);
    const int32_t u_head_8 = (int32_t)(u_head_8_state);
    const int32_t u_s_7 = (int32_t)(u_s_7_state);
    ALLVEC_READY<PIPE_MTE3>(4);
    ALLVEC_WAIT<PIPE_S>(4);
    PipeBarrier<PIPE_ALL>();
    if (my_tokens > 0) {
        if (u_head_8 < H) {
            const Tensor<bfloat16_t, Position::UB> slot_1155 = ub_cv_g.slot[0];
            const Tensor<int32_t, Position::UB> view_775 = ub_cv_g.slot[0].as<int32_t>();
            const Tensor<int32_t, Position::UB> r2s_ep_ub = ub_cv_g.slot[0].as<int32_t>();
            const Tensor<int32_t, Position::UB> r2s_ep_chunks = ub_cv_g.slot[0].as<int32_t>();
            const Tensor<bfloat16_t, Position::UB> slot_1156 = ub_cv_u.slot[0];
            const Tensor<float, Position::UB> view_776 = ub_cv_u.slot[0].as<float>();
            const Tensor<float, Position::UB> prob_ep_ub = ub_cv_u.slot[0].as<float>();
            const Tensor<float, Position::UB> prob_ep_chunks = ub_cv_u.slot[0].as<float>();
            const bool cmp_252 = u_s_7 > s_lo;
            int32_t gu_ub_slot_8_state = 0;
            int32_t h_ub_slot_17_state = 0;
            int32_t u_head_10_state = 0;
            if (cmp_252) {
                const int32_t h_col_off_1 = u_head_8 * 512;
                const int32_t rem_tok = s_hi - u_s_7;
                const int32_t idiv_242 = rem_tok / 1024;
                const int32_t idiv_243 = rem_tok % 1024;
                const bool idiv_244 = idiv_243 != 0;
                const bool idiv_245 = rem_tok < 0;
                const bool idiv_247 = idiv_245 == false;
                const bool idiv_248 = idiv_244 && idiv_247;
                const int32_t idiv_249 = (idiv_248) ? (1) : (0);
                const int32_t n_ep_wins = idiv_242 + idiv_249;
                int32_t gu_s_6_state = gu_ub_slot_7;
                int32_t h_s_8_state = h_ub_slot_16;
                for (int32_t w_ep = 0; w_ep < n_ep_wins; w_ep += 1) {
                    const int32_t gu_s_carry = (int32_t)(gu_s_6_state);
                    const int32_t h_s_carry = (int32_t)(h_s_8_state);
                    const int32_t w_s0 = u_s_7 + (w_ep * 1024);
                    const int32_t w_tok = Min(1024, s_hi - w_s0);
                    const int32_t w_meta = w_tok * 8;
                    const int32_t mul_117 = w_s0 * 8;
                    const int32_t add_525 = mul_117 + w_meta;
                    const GMTensor<int32_t> view_777 = row_to_sorted_pos[((u_head_8 * S_pad_topk) + mul_117)];
                    const int32_t mul_169 = w_meta * 4;
                    gm_to_ub_pad(r2s_ep_ub, view_777, 1, mul_169, 0, 0);
                    const GMTensor<float> view_778 = topk_probs[((u_head_8 * S_topk) + mul_117)];
                    gm_to_ub_pad(prob_ep_ub, view_778, 1, mul_169, 0, 0);
                    ev_idx_ready.set();
                    ev_idx_ready.wait();
                    const int32_t idiv_250 = w_tok / 4;
                    const int32_t idiv_251 = w_tok % 4;
                    const bool idiv_252 = idiv_251 != 0;
                    const bool idiv_253 = w_tok < 0;
                    const bool idiv_255 = idiv_253 != false;
                    const bool idiv_256 = idiv_252 && idiv_255;
                    const int32_t idiv_257 = (idiv_256) ? (1) : (0);
                    const int32_t n_full_w = idiv_250 - idiv_257;
                    const int32_t rem_w = w_tok & 3;
                    const bool cmp_253 = n_full_w > 0;
                    int32_t gu_s_3_state = 0;
                    int32_t h_s_5_state = 0;
                    if (cmp_253) {
                        const Tensor<bfloat16_t, Position::UB> slot_1157 = ub_work.get(gu_s_carry);
                        ev_gu_valid.wait();
                        for (int32_t t_i_1 = 0; t_i_1 < 4; t_i_1 += 1) {
                            const int32_t mul_122 = t_i_1 * 8;
                            for (int32_t k_i_1 = 0; k_i_1 < 8; k_i_1 += 1) {
                                const int32_t add_527 = mul_122 + k_i_1;
                                const Tensor<int32_t, Position::UB> point_28 = ub_cv_g.slot[0].as<int32_t>()[add_527];
                                const int64_t pos_k_1 = (int64_t)(point_28.load(0));
                                if (pos_k_1 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_779 =
                                        ub_work.get(gu_s_carry)[((mul_122 + k_i_1) * 512)];
                                    const GMTensor<bfloat16_t> view_780 = sorted_output[(pos_k_1 * 512)];
                                    gm_to_ub_pad(view_779, view_780, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const int32_t sub_445 = n_full_w - 1;
                        int32_t gu_s_1_state = gu_s_carry;
                        int32_t h_s_3_state = h_s_carry;
                        for (int32_t c_i = 0; c_i < sub_445; c_i += 1) {
                            const int32_t gu_s_carry_1 = (int32_t)(gu_s_1_state);
                            const int32_t h_s_carry_1 = (int32_t)(h_s_3_state);
                            const Tensor<bfloat16_t, Position::UB> slot_1158 = ub_work.get((gu_s_carry_1 + 1));
                            const int32_t mul_124 = ((c_i + 1) * 4) * 8;
                            ev_gu_valid.wait();
                            for (int32_t t_i_2 = 0; t_i_2 < 4; t_i_2 += 1) {
                                const int32_t mul_125 = t_i_2 * 8;
                                const int32_t mb_2 = mul_124 + mul_125;
                                for (int32_t k_i_2 = 0; k_i_2 < 8; k_i_2 += 1) {
                                    const int32_t add_534 = mb_2 + k_i_2;
                                    const Tensor<int32_t, Position::UB> point_29 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_534];
                                    const int64_t pos_k_2 = (int64_t)(point_29.load(0));
                                    if (pos_k_2 >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_781 =
                                            ub_work.get((gu_s_carry_1 + 1))[((mul_125 + k_i_2) * 512)];
                                        const GMTensor<bfloat16_t> view_782 = sorted_output[(pos_k_2 * 512)];
                                        gm_to_ub_pad(view_781, view_782, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const int32_t c_cl = c_i & 255;
                            const Tensor<bfloat16_t, Position::UB> slot_1159 = ub_work.get(gu_s_carry_1);
                            const Tensor<float, Position::UB> view_783 = ub_cv_u.slot[0].as<float>()[(c_cl * 32)];
                            const Tensor<int32_t, Position::UB> view_784 = ub_cv_g.slot[0].as<int32_t>()[(c_cl * 32)];
                            const int32_t add_539 = w_s0 + (c_i * 4);
                            const Tensor<bfloat16_t, Position::UB> slot_1160 = ub_h_bf16.get(h_s_carry_1);
                            const Tensor<bfloat16_t, Position::UB> view_785 = ub_h_bf16.get(h_s_carry_1);
                            const Tensor<bfloat16_t, Position::UB> out_slot_1 = ub_h_bf16.get(h_s_carry_1);
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_unpermute_4x8_512_1(
                                slot_1159.ptr(), view_783.ptr(), view_784.ptr(), out_slot_1.ptr());
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const int64_t s64_1 = (int64_t)(add_539);
                            const GMTensor<bfloat16_t> view_786 = out_routed[((s64_1 * H_dhead) + h_col_off_1)];
                            const int32_t sub_450 = H_dhead + -512;
                            ub_to_gm_pad(view_786, out_slot_1, 4, 1024, 0, sub_450 * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_s_2 = h_s_carry_1 + 1;
                            gu_s_1_state = gu_s_carry_1 + 1;
                            h_s_3_state = h_s_2;
                        }
                        const int32_t gu_s_1 = (int32_t)(gu_s_1_state);
                        const int32_t h_s_3 = (int32_t)(h_s_3_state);
                        const int32_t last_c = n_full_w - 1;
                        const int32_t last_cl = last_c & 255;
                        const Tensor<bfloat16_t, Position::UB> slot_1161 = ub_work.get(gu_s_1);
                        const Tensor<float, Position::UB> view_787 = ub_cv_u.slot[0].as<float>()[(last_cl * 32)];
                        const Tensor<int32_t, Position::UB> view_788 = ub_cv_g.slot[0].as<int32_t>()[(last_cl * 32)];
                        const int32_t add_542 = w_s0 + (last_c * 4);
                        const Tensor<bfloat16_t, Position::UB> slot_1162 = ub_h_bf16.get(h_s_3);
                        const Tensor<bfloat16_t, Position::UB> view_789 = ub_h_bf16.get(h_s_3);
                        const Tensor<bfloat16_t, Position::UB> out_slot_2 = ub_h_bf16.get(h_s_3);
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_unpermute_4x8_512_1(
                            slot_1161.ptr(), view_787.ptr(), view_788.ptr(), out_slot_2.ptr());
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const int64_t s64_2 = (int64_t)(add_542);
                        const GMTensor<bfloat16_t> view_790 = out_routed[((s64_2 * H_dhead) + h_col_off_1)];
                        const int32_t sub_453 = H_dhead + -512;
                        ub_to_gm_pad(view_790, out_slot_2, 4, 1024, 0, sub_453 * 2, 4);
                        ev_h_valid.set();
                        const int32_t h_s_4 = h_s_3 + 1;
                        gu_s_3_state = gu_s_1 + 1;
                        h_s_5_state = h_s_4;
                    } else {
                        gu_s_3_state = gu_s_carry;
                        h_s_5_state = h_s_carry;
                    }
                    const int32_t gu_s_3 = (int32_t)(gu_s_3_state);
                    const int32_t h_s_5 = (int32_t)(h_s_5_state);
                    const bool cmp_256 = rem_w > 0;
                    int32_t gu_s_5_state = 0;
                    int32_t h_s_7_state = 0;
                    if (cmp_256) {
                        const int32_t tail_cl = n_full_w & 255;
                        ev_gu_valid.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_1163 = ub_work.get(gu_s_3);
                        const int32_t mul_129 = (n_full_w * 4) * 8;
                        for (int32_t t_i_3 = 0; t_i_3 < rem_w; t_i_3 += 1) {
                            const int32_t mul_130 = t_i_3 * 8;
                            const int32_t mb_3 = mul_129 + mul_130;
                            for (int32_t k_i_3 = 0; k_i_3 < 8; k_i_3 += 1) {
                                const int32_t add_545 = mb_3 + k_i_3;
                                const Tensor<int32_t, Position::UB> point_30 = ub_cv_g.slot[0].as<int32_t>()[add_545];
                                const int64_t pos_k_3 = (int64_t)(point_30.load(0));
                                if (pos_k_3 >= 0LL) {
                                    const Tensor<bfloat16_t, Position::UB> view_791 =
                                        ub_work.get(gu_s_3)[((mul_130 + k_i_3) * 512)];
                                    const GMTensor<bfloat16_t> view_792 = sorted_output[(pos_k_3 * 512)];
                                    gm_to_ub_pad(view_791, view_792, 1, 1024, 0, 0, false, 0, 4);
                                }
                            }
                        }
                        ev_gu_ready.set();
                        const Tensor<bfloat16_t, Position::UB> slot_1164 = ub_work.get(gu_s_3);
                        const Tensor<float, Position::UB> view_793 = ub_cv_u.slot[0].as<float>()[(tail_cl * 32)];
                        const Tensor<int32_t, Position::UB> view_794 = ub_cv_g.slot[0].as<int32_t>()[(tail_cl * 32)];
                        const int32_t add_550 = w_s0 + (n_full_w * 4);
                        const Tensor<bfloat16_t, Position::UB> slot_1165 = ub_h_bf16.get(h_s_5);
                        const Tensor<bfloat16_t, Position::UB> view_795 = ub_h_bf16.get(h_s_5);
                        const Tensor<bfloat16_t, Position::UB> out_slot_3 = ub_h_bf16.get(h_s_5);
                        ev_gu_ready.wait();
                        ev_h_valid.wait();
                        ascrip::vf_unpermute_4x8_512_2(
                            slot_1164.ptr(), view_793.ptr(), view_794.ptr(), out_slot_3.ptr(), (int32_t)(rem_w));
                        ev_gu_valid.set();
                        ev_h_ready.set();
                        ev_h_ready.wait();
                        const int64_t s64_3 = (int64_t)(add_550);
                        const GMTensor<bfloat16_t> view_796 = out_routed[((s64_3 * H_dhead) + h_col_off_1)];
                        const int32_t sub_458 = H_dhead + -512;
                        ub_to_gm_pad(view_796, out_slot_3, rem_w, 1024, 0, sub_458 * 2, 4);
                        ev_h_valid.set();
                        const int32_t h_s_6 = h_s_5 + 1;
                        gu_s_5_state = gu_s_3 + 1;
                        h_s_7_state = h_s_6;
                    } else {
                        gu_s_5_state = gu_s_3;
                        h_s_7_state = h_s_5;
                    }
                    const int32_t gu_s_5 = (int32_t)(gu_s_5_state);
                    const int32_t h_s_7 = (int32_t)(h_s_7_state);
                    ev_idx_s2m2.set();
                    ev_idx_s2m2.wait();
                    ev_work_v2m2.set();
                    ev_work_v2m2.wait();
                    gu_s_6_state = gu_s_5;
                    h_s_8_state = h_s_7;
                }
                const int32_t gu_s_6 = (int32_t)(gu_s_6_state);
                const int32_t h_s_8 = (int32_t)(h_s_8_state);
                const int32_t u_head_9 = u_head_8 + 1;
                gu_ub_slot_8_state = gu_s_6;
                h_ub_slot_17_state = h_s_8;
                u_head_10_state = u_head_9;
            } else {
                gu_ub_slot_8_state = gu_ub_slot_7;
                h_ub_slot_17_state = h_ub_slot_16;
                u_head_10_state = u_head_8;
            }
            const int32_t gu_ub_slot_8 = (int32_t)(gu_ub_slot_8_state);
            const int32_t h_ub_slot_17 = (int32_t)(h_ub_slot_17_state);
            const int32_t u_head_10 = (int32_t)(u_head_10_state);
            const int32_t rem_h = H - u_head_10;
            if (rem_h > 0) {
                const int32_t idiv_258 = vid / rem_h;
                const int32_t idiv_259 = vid % rem_h;
                const bool idiv_260 = idiv_259 != 0;
                const bool idiv_261 = vid < 0;
                const bool idiv_262 = rem_h < 0;
                const bool idiv_263 = idiv_261 != idiv_262;
                const bool idiv_264 = idiv_260 && idiv_263;
                const int32_t idiv_265 = (idiv_264) ? (1) : (0);
                const int32_t div_2 = idiv_258 - idiv_265;
                const int32_t h_ep_start = vid - (div_2 * rem_h);
                int32_t gu_ub_slot_9_state = gu_ub_slot_8;
                int32_t h_ub_slot_18_state = h_ub_slot_17;
                for (int32_t h_i = 0; h_i < rem_h; h_i += 1) {
                    const int32_t gu_ub_slot_carry_2 = (int32_t)(gu_ub_slot_9_state);
                    const int32_t h_ub_slot_carry_5 = (int32_t)(h_ub_slot_18_state);
                    const int32_t h_off = h_i + h_ep_start;
                    const bool cmp_259 = h_off >= rem_h;
                    int32_t h_off_2_state = 0;
                    if (cmp_259) {
                        h_off_2_state = h_off - rem_h;
                    } else {
                        h_off_2_state = h_off;
                    }
                    const int32_t h_off_2 = (int32_t)(h_off_2_state);
                    const int32_t h_ep = u_head_10 + h_off_2;
                    const int32_t h_col_off_2 = h_ep * 512;
                    const int32_t rem_tok_1 = s_hi - s_lo;
                    const int32_t idiv_266 = rem_tok_1 / 1024;
                    const int32_t idiv_267 = rem_tok_1 % 1024;
                    const bool idiv_268 = idiv_267 != 0;
                    const bool idiv_269 = rem_tok_1 < 0;
                    const bool idiv_271 = idiv_269 == false;
                    const bool idiv_272 = idiv_268 && idiv_271;
                    const int32_t idiv_273 = (idiv_272) ? (1) : (0);
                    const int32_t n_ep_wins_1 = idiv_266 + idiv_273;
                    int32_t gu_s_13_state = gu_ub_slot_carry_2;
                    int32_t h_s_15_state = h_ub_slot_carry_5;
                    for (int32_t w_ep_1 = 0; w_ep_1 < n_ep_wins_1; w_ep_1 += 1) {
                        const int32_t gu_s_carry_2 = (int32_t)(gu_s_13_state);
                        const int32_t h_s_carry_2 = (int32_t)(h_s_15_state);
                        const int32_t w_s0_1 = s_lo + (w_ep_1 * 1024);
                        const int32_t w_tok_1 = Min(1024, s_hi - w_s0_1);
                        const int32_t w_meta_1 = w_tok_1 * 8;
                        const int32_t mul_134 = w_s0_1 * 8;
                        const int32_t add_553 = mul_134 + w_meta_1;
                        const GMTensor<int32_t> view_797 = row_to_sorted_pos[((h_ep * S_pad_topk) + mul_134)];
                        const int32_t mul_174 = w_meta_1 * 4;
                        gm_to_ub_pad(r2s_ep_ub, view_797, 1, mul_174, 0, 0);
                        const GMTensor<float> view_798 = topk_probs[((h_ep * S_topk) + mul_134)];
                        gm_to_ub_pad(prob_ep_ub, view_798, 1, mul_174, 0, 0);
                        ev_idx_ready.set();
                        ev_idx_ready.wait();
                        const int32_t idiv_274 = w_tok_1 / 4;
                        const int32_t idiv_275 = w_tok_1 % 4;
                        const bool idiv_276 = idiv_275 != 0;
                        const bool idiv_277 = w_tok_1 < 0;
                        const bool idiv_279 = idiv_277 != false;
                        const bool idiv_280 = idiv_276 && idiv_279;
                        const int32_t idiv_281 = (idiv_280) ? (1) : (0);
                        const int32_t n_full_w_1 = idiv_274 - idiv_281;
                        const int32_t rem_w_1 = w_tok_1 & 3;
                        const bool cmp_260 = n_full_w_1 > 0;
                        int32_t gu_s_10_state = 0;
                        int32_t h_s_12_state = 0;
                        if (cmp_260) {
                            const Tensor<bfloat16_t, Position::UB> slot_1166 = ub_work.get(gu_s_carry_2);
                            ev_gu_valid.wait();
                            for (int32_t t_i_4 = 0; t_i_4 < 4; t_i_4 += 1) {
                                const int32_t mul_139 = t_i_4 * 8;
                                for (int32_t k_i_4 = 0; k_i_4 < 8; k_i_4 += 1) {
                                    const int32_t add_555 = mul_139 + k_i_4;
                                    const Tensor<int32_t, Position::UB> point_31 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_555];
                                    const int64_t pos_k_4 = (int64_t)(point_31.load(0));
                                    if (pos_k_4 >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_799 =
                                            ub_work.get(gu_s_carry_2)[((mul_139 + k_i_4) * 512)];
                                        const GMTensor<bfloat16_t> view_800 = sorted_output[(pos_k_4 * 512)];
                                        gm_to_ub_pad(view_799, view_800, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const int32_t sub_464 = n_full_w_1 - 1;
                            int32_t gu_s_8_state = gu_s_carry_2;
                            int32_t h_s_10_state = h_s_carry_2;
                            for (int32_t c_i_1 = 0; c_i_1 < sub_464; c_i_1 += 1) {
                                const int32_t gu_s_carry_3 = (int32_t)(gu_s_8_state);
                                const int32_t h_s_carry_3 = (int32_t)(h_s_10_state);
                                const Tensor<bfloat16_t, Position::UB> slot_1167 = ub_work.get((gu_s_carry_3 + 1));
                                const int32_t mul_141 = ((c_i_1 + 1) * 4) * 8;
                                ev_gu_valid.wait();
                                for (int32_t t_i_5 = 0; t_i_5 < 4; t_i_5 += 1) {
                                    const int32_t mul_142 = t_i_5 * 8;
                                    const int32_t mb_5 = mul_141 + mul_142;
                                    for (int32_t k_i_5 = 0; k_i_5 < 8; k_i_5 += 1) {
                                        const int32_t add_562 = mb_5 + k_i_5;
                                        const Tensor<int32_t, Position::UB> point_32 =
                                            ub_cv_g.slot[0].as<int32_t>()[add_562];
                                        const int64_t pos_k_5 = (int64_t)(point_32.load(0));
                                        if (pos_k_5 >= 0LL) {
                                            const Tensor<bfloat16_t, Position::UB> view_801 =
                                                ub_work.get((gu_s_carry_3 + 1))[((mul_142 + k_i_5) * 512)];
                                            const GMTensor<bfloat16_t> view_802 = sorted_output[(pos_k_5 * 512)];
                                            gm_to_ub_pad(view_801, view_802, 1, 1024, 0, 0, false, 0, 4);
                                        }
                                    }
                                }
                                ev_gu_ready.set();
                                const int32_t c_cl_1 = c_i_1 & 255;
                                const Tensor<bfloat16_t, Position::UB> slot_1168 = ub_work.get(gu_s_carry_3);
                                const Tensor<float, Position::UB> view_803 = ub_cv_u.slot[0].as<float>()[(c_cl_1 * 32)];
                                const Tensor<int32_t, Position::UB> view_804 =
                                    ub_cv_g.slot[0].as<int32_t>()[(c_cl_1 * 32)];
                                const int32_t add_567 = w_s0_1 + (c_i_1 * 4);
                                const Tensor<bfloat16_t, Position::UB> slot_1169 = ub_h_bf16.get(h_s_carry_3);
                                const Tensor<bfloat16_t, Position::UB> view_805 = ub_h_bf16.get(h_s_carry_3);
                                const Tensor<bfloat16_t, Position::UB> out_slot_4 = ub_h_bf16.get(h_s_carry_3);
                                ev_gu_ready.wait();
                                ev_h_valid.wait();
                                ascrip::vf_unpermute_4x8_512_1(
                                    slot_1168.ptr(), view_803.ptr(), view_804.ptr(), out_slot_4.ptr());
                                ev_gu_valid.set();
                                ev_h_ready.set();
                                ev_h_ready.wait();
                                const int64_t s64_4 = (int64_t)(add_567);
                                const GMTensor<bfloat16_t> view_806 = out_routed[((s64_4 * H_dhead) + h_col_off_2)];
                                const int32_t sub_469 = H_dhead + -512;
                                ub_to_gm_pad(view_806, out_slot_4, 4, 1024, 0, sub_469 * 2, 4);
                                ev_h_valid.set();
                                const int32_t h_s_9 = h_s_carry_3 + 1;
                                gu_s_8_state = gu_s_carry_3 + 1;
                                h_s_10_state = h_s_9;
                            }
                            const int32_t gu_s_8 = (int32_t)(gu_s_8_state);
                            const int32_t h_s_10 = (int32_t)(h_s_10_state);
                            const int32_t last_c_1 = n_full_w_1 - 1;
                            const int32_t last_cl_1 = last_c_1 & 255;
                            const Tensor<bfloat16_t, Position::UB> slot_1170 = ub_work.get(gu_s_8);
                            const Tensor<float, Position::UB> view_807 = ub_cv_u.slot[0].as<float>()[(last_cl_1 * 32)];
                            const Tensor<int32_t, Position::UB> view_808 =
                                ub_cv_g.slot[0].as<int32_t>()[(last_cl_1 * 32)];
                            const int32_t add_570 = w_s0_1 + (last_c_1 * 4);
                            const Tensor<bfloat16_t, Position::UB> slot_1171 = ub_h_bf16.get(h_s_10);
                            const Tensor<bfloat16_t, Position::UB> view_809 = ub_h_bf16.get(h_s_10);
                            const Tensor<bfloat16_t, Position::UB> out_slot_5 = ub_h_bf16.get(h_s_10);
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_unpermute_4x8_512_1(
                                slot_1170.ptr(), view_807.ptr(), view_808.ptr(), out_slot_5.ptr());
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const int64_t s64_5 = (int64_t)(add_570);
                            const GMTensor<bfloat16_t> view_810 = out_routed[((s64_5 * H_dhead) + h_col_off_2)];
                            const int32_t sub_472 = H_dhead + -512;
                            ub_to_gm_pad(view_810, out_slot_5, 4, 1024, 0, sub_472 * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_s_11 = h_s_10 + 1;
                            gu_s_10_state = gu_s_8 + 1;
                            h_s_12_state = h_s_11;
                        } else {
                            gu_s_10_state = gu_s_carry_2;
                            h_s_12_state = h_s_carry_2;
                        }
                        const int32_t gu_s_10 = (int32_t)(gu_s_10_state);
                        const int32_t h_s_12 = (int32_t)(h_s_12_state);
                        const bool cmp_263 = rem_w_1 > 0;
                        int32_t gu_s_12_state = 0;
                        int32_t h_s_14_state = 0;
                        if (cmp_263) {
                            const int32_t tail_cl_1 = n_full_w_1 & 255;
                            ev_gu_valid.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_1172 = ub_work.get(gu_s_10);
                            const int32_t mul_146 = (n_full_w_1 * 4) * 8;
                            for (int32_t t_i_6 = 0; t_i_6 < rem_w_1; t_i_6 += 1) {
                                const int32_t mul_147 = t_i_6 * 8;
                                const int32_t mb_6 = mul_146 + mul_147;
                                for (int32_t k_i_6 = 0; k_i_6 < 8; k_i_6 += 1) {
                                    const int32_t add_573 = mb_6 + k_i_6;
                                    const Tensor<int32_t, Position::UB> point_33 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_573];
                                    const int64_t pos_k_6 = (int64_t)(point_33.load(0));
                                    if (pos_k_6 >= 0LL) {
                                        const Tensor<bfloat16_t, Position::UB> view_811 =
                                            ub_work.get(gu_s_10)[((mul_147 + k_i_6) * 512)];
                                        const GMTensor<bfloat16_t> view_812 = sorted_output[(pos_k_6 * 512)];
                                        gm_to_ub_pad(view_811, view_812, 1, 1024, 0, 0, false, 0, 4);
                                    }
                                }
                            }
                            ev_gu_ready.set();
                            const Tensor<bfloat16_t, Position::UB> slot_1173 = ub_work.get(gu_s_10);
                            const Tensor<float, Position::UB> view_813 = ub_cv_u.slot[0].as<float>()[(tail_cl_1 * 32)];
                            const Tensor<int32_t, Position::UB> view_814 =
                                ub_cv_g.slot[0].as<int32_t>()[(tail_cl_1 * 32)];
                            const int32_t add_578 = w_s0_1 + (n_full_w_1 * 4);
                            const Tensor<bfloat16_t, Position::UB> slot_1174 = ub_h_bf16.get(h_s_12);
                            const Tensor<bfloat16_t, Position::UB> view_815 = ub_h_bf16.get(h_s_12);
                            const Tensor<bfloat16_t, Position::UB> out_slot_6 = ub_h_bf16.get(h_s_12);
                            ev_gu_ready.wait();
                            ev_h_valid.wait();
                            ascrip::vf_unpermute_4x8_512_2(
                                slot_1173.ptr(), view_813.ptr(), view_814.ptr(), out_slot_6.ptr(), (int32_t)(rem_w_1));
                            ev_gu_valid.set();
                            ev_h_ready.set();
                            ev_h_ready.wait();
                            const int64_t s64_6 = (int64_t)(add_578);
                            const GMTensor<bfloat16_t> view_816 = out_routed[((s64_6 * H_dhead) + h_col_off_2)];
                            const int32_t sub_477 = H_dhead + -512;
                            ub_to_gm_pad(view_816, out_slot_6, rem_w_1, 1024, 0, sub_477 * 2, 4);
                            ev_h_valid.set();
                            const int32_t h_s_13 = h_s_12 + 1;
                            gu_s_12_state = gu_s_10 + 1;
                            h_s_14_state = h_s_13;
                        } else {
                            gu_s_12_state = gu_s_10;
                            h_s_14_state = h_s_12;
                        }
                        const int32_t gu_s_12 = (int32_t)(gu_s_12_state);
                        const int32_t h_s_14 = (int32_t)(h_s_14_state);
                        ev_idx_s2m2.set();
                        ev_idx_s2m2.wait();
                        ev_work_v2m2.set();
                        ev_work_v2m2.wait();
                        gu_s_13_state = gu_s_12;
                        h_s_15_state = h_s_14;
                    }
                    const int32_t gu_s_13 = (int32_t)(gu_s_13_state);
                    const int32_t h_s_15 = (int32_t)(h_s_15_state);
                    gu_ub_slot_9_state = gu_s_13;
                    h_ub_slot_18_state = h_s_15;
                }
            }
        }
    }
    WAIT_CUBE<PIPE_S>(0);
    WAIT_CUBE<PIPE_S>(0);
    WAIT_CUBE<PIPE_S>(2);
    WAIT_CUBE<PIPE_S>(2);
    return;
}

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

#ifndef LOCAL_MOE_FFN_BF16_D512_TILING_H
#define LOCAL_MOE_FFN_BF16_D512_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LocalMoeFfnBf16D512TilingData)
TILING_DATA_FIELD_DEF(int32_t, G);
TILING_DATA_FIELD_DEF(int32_t, V);
TILING_DATA_FIELD_DEF(int32_t, G2_tile_m);
TILING_DATA_FIELD_DEF(int32_t, G2_hrows);
TILING_DATA_FIELD_DEF(int32_t, H);
TILING_DATA_FIELD_DEF(int32_t, S);
TILING_DATA_FIELD_DEF(int32_t, E_per_h);
TILING_DATA_FIELD_DEF(int32_t, Eh_pad);
TILING_DATA_FIELD_DEF(int32_t, VH);
TILING_DATA_FIELD_DEF(int32_t, E_pad);
TILING_DATA_FIELD_DEF(int32_t, S_topk);
TILING_DATA_FIELD_DEF(int32_t, S_pad_topk);
TILING_DATA_FIELD_DEF(int32_t, N_cap);
TILING_DATA_FIELD_DEF(int32_t, T_cap);
TILING_DATA_FIELD_DEF(int32_t, H_dhead);
TILING_DATA_FIELD_DEF(int32_t, R);
TILING_DATA_FIELD_DEF(int32_t, E);
TILING_DATA_FIELD_DEF(int32_t, M_sh);
TILING_DATA_FIELD_DEF(int32_t, M_sh_buf);
TILING_DATA_FIELD_DEF(int32_t, M0);
TILING_DATA_FIELD_DEF(int32_t, M1);
TILING_DATA_FIELD_DEF(int32_t, M2);
TILING_DATA_FIELD_DEF(int32_t, M_max);
TILING_DATA_FIELD_DEF(int32_t, SH_WS_SLOTS);
TILING_DATA_FIELD_DEF(int32_t, has_mod);
TILING_DATA_FIELD_DEF(int32_t, sh_predrain_waves);
TILING_DATA_FIELD_DEF(int32_t, D_expert);
TILING_DATA_FIELD_DEF(int32_t, D_hidden_sh);
TILING_DATA_FIELD_DEF(int32_t, D_inter_sh);
TILING_DATA_FIELD_DEF(int32_t, Sh_fc1_rows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LocalMoeFfnBf16D512, LocalMoeFfnBf16D512TilingData)
} // namespace optiling

#endif // LOCAL_MOE_FFN_BF16_D512_TILING_H

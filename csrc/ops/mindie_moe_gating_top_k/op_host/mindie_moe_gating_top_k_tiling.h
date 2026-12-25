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

#ifndef MINDIE_MOE_GATING_TOP_K_TILING_H
#define MINDIE_MOE_GATING_TOP_K_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MindieMoeGatingTopKTilingData)
TILING_DATA_FIELD_DEF(int32_t, G);
TILING_DATA_FIELD_DEF(int32_t, S);
TILING_DATA_FIELD_DEF(int32_t, H);
TILING_DATA_FIELD_DEF(int32_t, D);
TILING_DATA_FIELD_DEF(int32_t, E);
TILING_DATA_FIELD_DEF(int32_t, K);
TILING_DATA_FIELD_DEF(int32_t, HD);
TILING_DATA_FIELD_DEF(int32_t, has_gate_lo);
TILING_DATA_FIELD_DEF(int32_t, has_bias);
TILING_DATA_FIELD_DEF(int32_t, route_norm);
TILING_DATA_FIELD_DEF(float, route_scale);
TILING_DATA_FIELD_DEF(float, norm_eps);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MindieMoeGatingTopK, MindieMoeGatingTopKTilingData)
} // namespace optiling

#endif // MINDIE_MOE_GATING_TOP_K_TILING_H

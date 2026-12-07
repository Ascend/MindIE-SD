// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MindieSolAttnTilingData)
TILING_DATA_FIELD_DEF(int32_t, B);
TILING_DATA_FIELD_DEF(int32_t, T);
TILING_DATA_FIELD_DEF(int32_t, H);
TILING_DATA_FIELD_DEF(int32_t, NT);
TILING_DATA_FIELD_DEF(int32_t, QT);
TILING_DATA_FIELD_DEF(int32_t, NG);
TILING_DATA_FIELD_DEF(int32_t, QT8);
TILING_DATA_FIELD_DEF(int32_t, TL);
TILING_DATA_FIELD_DEF(int32_t, sink_begin);
TILING_DATA_FIELD_DEF(int32_t, sink_end);
TILING_DATA_FIELD_DEF(float, scale);
TILING_DATA_FIELD_DEF(float, log2_scale);
TILING_DATA_FIELD_DEF(float, tau);
TILING_DATA_FIELD_DEF(float, inv_tail_len);
TILING_DATA_FIELD_DEF(float, inv_nt);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MindieSolAttn, MindieSolAttnTilingData)
} // namespace optiling

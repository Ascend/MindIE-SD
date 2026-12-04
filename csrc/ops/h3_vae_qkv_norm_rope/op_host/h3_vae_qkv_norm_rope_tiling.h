/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef H3_VAE_QKV_NORM_ROPE_TILING_H
#define H3_VAE_QKV_NORM_ROPE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
struct H3VaeQkvNormRopeCompileInfo {
    uint32_t aivNum;
};

BEGIN_TILING_DATA_DEF(H3VaeQkvNormRopeTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, seq);
TILING_DATA_FIELD_DEF(uint32_t, cosBatch);
TILING_DATA_FIELD_DEF(uint32_t, sinBatch);
TILING_DATA_FIELD_DEF(uint32_t, copyValue);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(H3VaeQkvNormRope, H3VaeQkvNormRopeTilingData)
} // namespace optiling

#endif // H3_VAE_QKV_NORM_ROPE_TILING_H

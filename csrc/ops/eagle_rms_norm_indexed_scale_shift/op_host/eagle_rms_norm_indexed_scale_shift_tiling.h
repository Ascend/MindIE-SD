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
#ifndef EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_TILING_H
#define EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(EagleRmsNormIndexedScaleShiftTilingData)
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
TILING_DATA_FIELD_DEF(int64_t, indexedRows);
TILING_DATA_FIELD_DEF(int64_t, xRowStride);
TILING_DATA_FIELD_DEF(uint32_t, usedCores);
TILING_DATA_FIELD_DEF(uint32_t, extraCoreCount);
TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
TILING_DATA_FIELD_DEF(uint32_t, alignedSize);
TILING_DATA_FIELD_DEF(uint32_t, weightOffset);
TILING_DATA_FIELD_DEF(uint32_t, normOffset);
TILING_DATA_FIELD_DEF(uint32_t, xOffset);
TILING_DATA_FIELD_DEF(uint32_t, scaleOffset);
TILING_DATA_FIELD_DEF(uint32_t, shiftOffset);
TILING_DATA_FIELD_DEF(uint32_t, yOffset);
TILING_DATA_FIELD_DEF(uint32_t, arenaBytes);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EagleRmsNormIndexedScaleShift, EagleRmsNormIndexedScaleShiftTilingData)
} // namespace optiling
#endif

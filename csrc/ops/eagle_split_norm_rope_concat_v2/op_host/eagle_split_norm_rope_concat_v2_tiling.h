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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_TILING_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatV2CommonTilingData)
TILING_DATA_FIELD_DEF(int64_t, batch);
TILING_DATA_FIELD_DEF(int64_t, seq);
TILING_DATA_FIELD_DEF(int64_t, qHeads);
TILING_DATA_FIELD_DEF(int64_t, kHeads);
TILING_DATA_FIELD_DEF(int64_t, vHeads);
TILING_DATA_FIELD_DEF(uint32_t, rotaryDim);
TILING_DATA_FIELD_DEF(uint32_t, ropeWidth);
TILING_DATA_FIELD_DEF(uint32_t, ropeType);
TILING_DATA_FIELD_DEF(uint32_t, normType);
TILING_DATA_FIELD_DEF(uint32_t, ropeBatch);
TILING_DATA_FIELD_DEF(uint32_t, outputBnsd);
TILING_DATA_FIELD_DEF(uint32_t, inputLayout);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(uint32_t, tokenTileQ);
TILING_DATA_FIELD_DEF(uint32_t, tokenTileK);
TILING_DATA_FIELD_DEF(uint32_t, tokenTileV);
TILING_DATA_FIELD_DEF(uint32_t, ropeCacheTokens);
TILING_DATA_FIELD_DEF(uint32_t, ropeCacheSlots);
TILING_DATA_FIELD_DEF(uint32_t, kCacheMode);
END_TILING_DATA_DEF;

// Nested tiling structures must also be registered under <type>Op.
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2CommonTilingDataOp, EagleSplitNormRopeConcatV2CommonTilingData)

BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatV2TilingData)
TILING_DATA_FIELD_DEF_STRUCT(EagleSplitNormRopeConcatV2CommonTilingData, common);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2, EagleSplitNormRopeConcatV2TilingData)

BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatV2IndexedTilingData)
TILING_DATA_FIELD_DEF_STRUCT(EagleSplitNormRopeConcatV2CommonTilingData, common);
TILING_DATA_FIELD_DEF(uint32_t, weightGroups);
TILING_DATA_FIELD_DEF(uint32_t, tokenBytes);
TILING_DATA_FIELD_DEF(uint32_t, groupBytes);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_20012, EagleSplitNormRopeConcatV2IndexedTilingData)

BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatV2GroupedTilingData)
TILING_DATA_FIELD_DEF_STRUCT(EagleSplitNormRopeConcatV2CommonTilingData, common);
TILING_DATA_FIELD_DEF(uint32_t, sectionCount);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, sections);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_1011, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_1012, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_1021, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_1022, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_1032, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_11011, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_11012, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_11021, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_11022, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_11032, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_31012, EagleSplitNormRopeConcatV2GroupedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatV2_41012, EagleSplitNormRopeConcatV2GroupedTilingData)
} // namespace optiling
#endif // EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_TILING_H

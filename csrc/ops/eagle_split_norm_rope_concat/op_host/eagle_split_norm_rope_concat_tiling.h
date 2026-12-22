/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_TILING_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
// Dense keys retain the original wire format. Only partitioned keys append a field.
#define EAGLE_ENRC_TILING_FIELDS \
    TILING_DATA_FIELD_DEF(int64_t, batch); \
    TILING_DATA_FIELD_DEF(int64_t, seq); \
    TILING_DATA_FIELD_DEF(int64_t, qHeads); \
    TILING_DATA_FIELD_DEF(int64_t, kHeads); \
    TILING_DATA_FIELD_DEF(int64_t, vHeads); \
    TILING_DATA_FIELD_DEF(uint32_t, dim); \
    TILING_DATA_FIELD_DEF(uint32_t, rotaryDim); \
    TILING_DATA_FIELD_DEF(uint32_t, ropeWidth); \
    TILING_DATA_FIELD_DEF(uint32_t, ropeType); \
    TILING_DATA_FIELD_DEF(uint32_t, normType); \
    TILING_DATA_FIELD_DEF(uint32_t, ropeBatch); \
    TILING_DATA_FIELD_DEF(uint32_t, outputBnsd); \
    TILING_DATA_FIELD_DEF(float, eps); \
    TILING_DATA_FIELD_DEF(uint32_t, headTile); \
    TILING_DATA_FIELD_DEF(uint32_t, tokenTileQ); \
    TILING_DATA_FIELD_DEF(uint32_t, tokenTileK); \
    TILING_DATA_FIELD_DEF(uint32_t, tokenTileV); \
    TILING_DATA_FIELD_DEF(uint32_t, ropeCacheTokens); \
    TILING_DATA_FIELD_DEF(uint32_t, targetRows); \
    TILING_DATA_FIELD_DEF(uint32_t, outputQueues910); \
    TILING_DATA_FIELD_DEF(uint32_t, tokenTile910);

BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatTilingData)
EAGLE_ENRC_TILING_FIELDS
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(EagleSplitNormRopeConcatPartitionedTilingData)
EAGLE_ENRC_TILING_FIELDS
TILING_DATA_FIELD_DEF(uint32_t, numHeadPartitions);
END_TILING_DATA_DEF;

#undef EAGLE_ENRC_TILING_FIELDS

REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat, EagleSplitNormRopeConcatTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcatMxQuant, EagleSplitNormRopeConcatTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_211, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_212, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_221, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_222, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_311, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_312, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_321, EagleSplitNormRopeConcatPartitionedTilingData)
REGISTER_TILING_DATA_CLASS(EagleSplitNormRopeConcat_322, EagleSplitNormRopeConcatPartitionedTilingData)
} // namespace optiling
#endif

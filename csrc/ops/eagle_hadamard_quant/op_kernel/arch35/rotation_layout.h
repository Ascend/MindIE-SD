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

#include <cstdint>

namespace RotateQuantAptOpt {
// Keep these values stable: rotationIsNz occupies one byte in the CANN tiling ABI.
enum RotationLayout : uint8_t {
    ROTATION_ND = 0,
    ROTATION_PACKED = 1, // CANN: [B,rowTile,columnTile,row,column].
    ROTATION_L1_NZ = 2, // MindIE: [B,columnTile,rowTile,row,column].
};
} // namespace RotateQuantAptOpt

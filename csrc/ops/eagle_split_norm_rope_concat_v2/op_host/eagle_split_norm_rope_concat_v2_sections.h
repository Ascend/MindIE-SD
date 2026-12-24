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

namespace eagle_snrc_v2 {
constexpr int64_t MAX_SECTIONS = 64;

inline bool IsProSections(const int64_t *widths, int64_t count) {
    return widths != nullptr &&
        ((count == 1 && widths[0] == 32) || (count == 3 && widths[0] == 32 && widths[1] == 48 && widths[2] == 48));
}

// Resolve a present list to the prefix width shared by shape inference and tiling.
inline const char *ResolveSections(
    const int64_t *widths, int64_t count, int64_t dim, int64_t ropeType, int64_t &rotaryDim) {
    if (count < 1 || count > MAX_SECTIONS || widths == nullptr) {
        return "rotary_dim must contain 1 to 64 widths";
    }
    int64_t total = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (widths[i] <= 0 || widths[i] % 2 != 0) {
            return "rotary_dim widths must be positive even integers";
        }
        if (widths[i] > dim - total) {
            return "sum of rotary_dim exceeds head_dim";
        }
        total += widths[i];
    }
    if (ropeType == 1 && count > 1 && dim != 128) {
        return "grouped Half requires head_dim=128";
    }
    if (!((dim == 128 && total % 32 == 0) || (dim == 64 && total == 48))) {
        return "rotary_dim must total 32, 64, 96 or 128 for head_dim=128, or 48 for head_dim=64";
    }
    rotaryDim = total;
    return nullptr;
}
} // namespace eagle_snrc_v2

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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_CONFIG_950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_CONFIG_950_H

#include <cstdint>

namespace eagle_snrc_v2 {
enum class NormMode { Fp32, Rounded, Bf16Gain };
enum class InputLayout : uint32_t { Packed, SH3D, BHS3D };
enum class KCacheMode : uint32_t { None, Raw, Normalized };
constexpr uint32_t MAX_HEADS_950 = 128;
constexpr uint32_t OUTPUT_SLOTS_950 = 3;
constexpr uint32_t ROPE_CACHE_SLOTS_950 = 2;
constexpr uint32_t INDEXED_HEADS_950 = 24;
constexpr uint32_t INDEXED_TILE_950 = 5;
constexpr uint32_t INDEXED_WINDOW_950 = 60;
} // namespace eagle_snrc_v2
#endif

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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_CONFIG_950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_CONFIG_950_H

#include <cstdint>

namespace eagle_snrc {
constexpr uint32_t MAX_HEADS_950 = 128;
constexpr uint32_t OUTPUT_SLOTS_950 = 2;
// A V tile owns two adjacent 32-token groups for one batch and one head.
constexpr uint32_t V_TILE_TOKENS = 64;
constexpr uint32_t V_GROUP_TOKENS = V_TILE_TOKENS / 2;
constexpr uint32_t MX_OUTPUT_BITS = 8;
constexpr uint32_t ROPE_CACHE_SLOTS_950 = 2;

// Q/K consume 256 BF16 values per vector iteration. A partial iteration
// reads padding within its own queue slot and masks the output. V uses
// two independent 128-lane vectors, one per 32-token sequence group.
struct MxWorkspace950 {
    uint32_t inputBytes;
    uint32_t valueBytes;
    uint32_t groups;
    uint32_t scratchBytes;
};

#if defined(__NPU_ARCH__)
__aicore__
#endif
    inline MxWorkspace950
    MxWorkspace(uint32_t rows, uint32_t dim, bool quantQk, bool quantV, bool bnsd) {
    const uint32_t elements = rows * dim;
    const uint32_t aligned = quantQk ? (elements + 255) / 256 * 256 : elements;
    const uint32_t value = quantV ? V_TILE_TOKENS * dim + (128 - dim) : 0;
    uint32_t groups = quantQk ? (aligned / 32 + 127) / 128 * 128 : 0;
    if (quantV && groups < 256) {
        groups = 256;
    }
    // For BNSD, keep dense scale bytes plus one unaligned vector read guard.
    const uint32_t codes = quantQk && bnsd ? groups + 256 : 0;
    return {aligned * 2, value * 2, groups, groups * 4 + codes};
}

// One MX queue allocation owns both DMA sources. In BNSD each head starts
// on a fresh UB block, even when its last token only adds two scale bytes.
struct OutputLayout950 {
    uint32_t dataBytes;
    uint32_t scaleHeadStride;
    uint32_t bytes;
};

#if defined(__NPU_ARCH__)
__aicore__
#endif
    inline OutputLayout950
    OutputLayout(uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t bits, bool bnsd) {
    const uint32_t elements = tokens * heads * dim;
    if (bits == 0) {
        return {0, 0, 0};
    }
    const uint32_t data = elements * bits / 8;
    const uint32_t stride = bnsd ? (tokens * (dim / 32) + 31) / 32 * 32 : dim / 32;
    const uint32_t scales = bnsd ? heads * stride : (elements / 32 + 31) / 32 * 32;
    return {data, stride, data + scales};
}

// Reserve FP8 capacity for either MX format. The actual payload and scale
// offsets still follow the selected format. Floating outputs reuse the input.
#if defined(__NPU_ARCH__)
__aicore__
#endif
    inline uint32_t
    QuantSlotBytes(uint32_t tokens, uint32_t heads, uint32_t dim, bool enabled, bool bnsd) {
    return OutputLayout(tokens, heads, dim, enabled ? MX_OUTPUT_BITS : 0, bnsd).bytes;
}

#if defined(__NPU_ARCH__)
__aicore__
#endif
    inline constexpr uint32_t
    ValueQuantBytes(uint32_t dim) {
    return V_TILE_TOKENS * dim + 2 * dim;
}
} // namespace eagle_snrc
#endif

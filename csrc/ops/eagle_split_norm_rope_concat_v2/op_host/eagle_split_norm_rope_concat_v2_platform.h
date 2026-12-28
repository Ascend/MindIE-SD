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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_PLATFORM_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_PLATFORM_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include "../op_kernel/eagle_split_norm_rope_concat_v2_config_950.h"

namespace eagle_snrc_v2 {
// Prefer the platform architecture API without requiring its type or enumerators
// in SDKs that predate 3510. Both expressions participate in substitution.
template <typename Platform, typename Arch = decltype(std::declval<Platform &>().GetCurNpuArch())>
auto IsAscend950(Platform &platform, int) -> decltype(Arch::DAV_3510, bool()) {
    return platform.GetCurNpuArch() == Arch::DAV_3510;
}

template <typename Platform> bool IsAscend950(Platform &platform, long) {
    // Compatibility with the existing Eagle BSA/quant-BSA Host implementation:
    // SocVersion code 4 identifies 950 without referencing a new SDK enum name.
    constexpr uint32_t socVersion950 = 4;
    return static_cast<uint32_t>(platform.GetSocVersion()) == socVersion950;
}

struct TilePlan950 {
    uint32_t targetRows = 0;
    uint32_t qTokens = 0;
    uint32_t kTokens = 0;
    uint32_t vTokens = 0;
    uint32_t cacheTokens = 0;
    uint32_t cacheSlots = 0;
    uint64_t required = 0;
    uint64_t available = 0;
};

inline uint64_t Get950UbLimit(uint64_t queriedUb) {
    // Physical UB is at most 256 KiB. Reserve stack/API space before planning.
    constexpr uint64_t reserve = 8 * 1024;
    const uint64_t physical = std::min<uint64_t>(queriedUb, 256 * 1024);
    return physical > reserve ? (physical - reserve) / 32 * 32 : 0;
}

inline bool Build950IndexedPlan(uint64_t queriedUb, uint32_t maxSpan, uint32_t groups, TilePlan950 &plan) {
    plan.available = Get950UbLimit(queriedUb);
    // Two Q/K inputs, three rotating outputs, one V slot, three maps and two FP32 weight tables.
    constexpr uint64_t rowBytes = INDEXED_HEADS_950 * 128 * sizeof(uint16_t);
    const uint64_t fixed = 128 * (3 * sizeof(uint32_t) + 2 * groups * sizeof(float));
    for (uint32_t tile = std::min(maxSpan, INDEXED_TILE_950); tile > 0; --tile) {
        const uint64_t base = (3 + OUTPUT_SLOTS_950) * tile * rowBytes + fixed;
        for (uint32_t n = INDEXED_WINDOW_950 / tile; n > 0; --n) {
            // Full windows end on a tile boundary so Q, K and V always consume the same run list.
            const uint32_t window = std::min(maxSpan, n * tile);
            const uint32_t slots = window == maxSpan ? 1 : ROPE_CACHE_SLOTS_950;
            const uint64_t phases = (2 * window * 48 + 128 - 48) * sizeof(float);
            const uint64_t indices = (window * sizeof(int64_t) + 31) / 32 * 32;
            const uint64_t required = base + slots * (phases + 2 * indices);
            if (required <= plan.available) {
                plan.qTokens = plan.kTokens = plan.vTokens = tile;
                plan.targetRows = tile * INDEXED_HEADS_950;
                plan.cacheTokens = window;
                plan.cacheSlots = slots;
                plan.required = required;
                return true;
            }
        }
    }
    return false;
}

inline uint32_t Get950TokenTile(uint32_t target, uint32_t heads) {
    return std::max(1U, (2 * target + heads) / (2 * heads));
}

// Each slot contains adjacent cosine and sine regions. The last sine row
// must permit a full VF load even for compact or partially rotated heads.
inline bool Plan950Cache(
    TilePlan950 &plan, uint64_t base, uint32_t dim, uint32_t width, uint32_t phaseBytes, uint32_t maxSpan) {
    const uint32_t stride = dim == 64 ? dim : width;
    const uint64_t guard = ((dim - stride) * phaseBytes + 31) / 32 * 32;
    const uint64_t row = 2 * stride * phaseBytes;
    // ProcessBatch never prefetches when every core's interval fits in one window.
    if (base + guard + maxSpan * row <= plan.available) {
        plan.cacheSlots = 1;
        plan.cacheTokens = maxSpan;
    } else {
        if (base + ROPE_CACHE_SLOTS_950 * (guard + row) > plan.available) {
            return false;
        }
        plan.cacheSlots = ROPE_CACHE_SLOTS_950;
        plan.cacheTokens = ((plan.available - base) / plan.cacheSlots - guard) / row;
        if (dim == 64) {
            plan.cacheTokens = std::min(plan.cacheTokens, 128U);
        }
    }
    plan.required = base + plan.cacheSlots * (guard + plan.cacheTokens * row);
    return true;
}

inline bool Build950Plan(int64_t qHeads, int64_t kHeads, int64_t vHeads, uint32_t width, uint64_t queriedUb,
    TilePlan950 &plan, uint32_t dim, uint32_t phaseBytes, uint32_t maxSpan, bool fp32Weights) {
    if (qHeads < 1 || qHeads > MAX_HEADS_950 || kHeads < 1 || kHeads > MAX_HEADS_950 || vHeads < 1 ||
        vHeads > MAX_HEADS_950 || width == 0 || width > dim || maxSpan == 0 ||
        (phaseBytes != sizeof(uint16_t) && phaseBytes != sizeof(float)) ||
        (dim == 64 ? (width != 24 && width != 48) : width % 16 != 0)) {
        return false;
    }
    plan.available = Get950UbLimit(queriedUb);
    const uint64_t rowBytes = dim * sizeof(uint16_t);
    const uint64_t weightBytes = dim * (fp32Weights ? sizeof(float) : sizeof(uint16_t));
    const uint64_t fixed = 2 * weightBytes + 3 * dim * sizeof(uint32_t);
    if (dim == 64) {
        constexpr uint32_t tokens = 2;
        const uint64_t base = fixed + tokens * rowBytes * ((2 + OUTPUT_SLOTS_950) * std::max(qHeads, kHeads) + vHeads);
        plan.targetRows = tokens * static_cast<uint32_t>(std::max(qHeads, kHeads));
        plan.qTokens = tokens;
        plan.kTokens = tokens;
        plan.vTokens = tokens;
        return Plan950Cache(plan, base, dim, width, phaseBytes, maxSpan);
    }
    for (uint32_t target = 128; target >= 98; --target) {
        const uint32_t q = Get950TokenTile(target, qHeads);
        const uint32_t k = Get950TokenTile(target, kHeads);
        const uint32_t v = Get950TokenTile(target, vHeads);
        // Two shared Q/K input slots and three rotating output slots must each
        // fit either branch. V transforms in place in its single bound queue.
        const uint64_t normSlot = std::max(q * qHeads, k * kHeads) * rowBytes;
        const uint64_t valueSlot = v * vHeads * rowBytes;
        const uint64_t base = (2 + OUTPUT_SLOTS_950) * normSlot + valueSlot + fixed;
        if (!Plan950Cache(plan, base, dim, width, phaseBytes, maxSpan)) {
            continue;
        }
        plan.targetRows = target;
        plan.qTokens = q;
        plan.kTokens = k;
        plan.vTokens = v;
        return true;
    }
    return false;
}

} // namespace eagle_snrc_v2
#endif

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

#include <cassert>
#include "eagle_split_norm_rope_concat_v2_platform.h"

int main() {
    using namespace eagle_snrc_v2;
    const auto check = [](uint32_t span, bool fp32, uint32_t slots, uint32_t tokens, uint64_t bytes) {
        TilePlan950 plan{};
        assert(Build950Plan(64, 8, 8, 48, 256 * 1024, plan, 128, 4, span, fp32));
        assert(plan.cacheSlots == slots && plan.cacheTokens == tokens);
        assert(plan.required == bytes && plan.required <= plan.available);
    };
    // At span 142, keeping a single slot with FP32 weights would exceed the usable UB by 64 bytes.
    check(141, true, 1, 141, 253632);
    check(142, false, 1, 142, 253504);
    check(142, true, 2, 70, 253568);
}

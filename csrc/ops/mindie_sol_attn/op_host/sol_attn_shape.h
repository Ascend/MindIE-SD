// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

#pragma once

#include "sol_attn_raw_workspace.h"
#include "sol_attn_a5_sequential_workspace.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sol_attn {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kBlockSize = 64;
constexpr int64_t kGroupSize = 64;
constexpr int64_t kMaxTokens = 65536 * kBlockSize;
constexpr uint32_t kA2MaxCubes = 24;
constexpr double kLog2E = 1.4426950408889634;
constexpr int64_t kMaxOffset = std::numeric_limits<int32_t>::max();

struct Shape {
    int64_t batch;
    int64_t tokens;
    int64_t heads;
    int64_t blocks;
    int64_t query_tiles;
    int64_t groups;
    int64_t padded_query_tiles;
    int64_t padded_lse;

    int64_t BatchHeads() const { return batch * heads; }
    int64_t PaddedBlocks() const { return groups * kGroupSize; }
};

inline bool MakeShape(int64_t batch, int64_t tokens, int64_t heads, Shape &shape) {
    if (batch <= 0 || tokens <= 0 || tokens > kMaxTokens || heads <= 0 || batch > kMaxOffset / heads) {
        return false;
    }
    const int64_t blocks = (tokens + kBlockSize - 1) / kBlockSize;
    const int64_t query_tiles = (blocks + 1) / 2;
    const int64_t groups = (blocks + kGroupSize - 1) / kGroupSize;
    shape = {batch, tokens, heads, blocks, query_tiles, groups, (query_tiles + 7) / 8 * 8, (tokens + 7) / 8 * 8};
    return shape.BatchHeads() <= kMaxOffset / (tokens * kHeadDim) &&
        shape.BatchHeads() <= kMaxOffset / (query_tiles * shape.PaddedBlocks());
}

inline sol_attn_raw_workspace::SequentialWorkspace A2Workspace(const Shape &shape) {
    return sol_attn_raw_workspace::GetSequentialWorkspace(
        shape.batch, shape.heads, shape.blocks, shape.query_tiles, shape.groups, shape.padded_query_tiles);
}

inline sol_attn_a5_workspace::SequentialWorkspace A5Workspace(const Shape &shape) {
    return sol_attn_a5_workspace::GetSequentialWorkspace(shape.BatchHeads(), shape.blocks, shape.query_tiles,
        shape.groups, shape.PaddedBlocks(), shape.padded_query_tiles);
}

inline bool FitsWorkspace(const Shape &shape, bool a5) {
    if (a5) {
        return shape.BatchHeads() <= kMaxOffset / (shape.PaddedBlocks() * kHeadDim) &&
            A5Workspace(shape).bytes <= static_cast<size_t>(kMaxOffset);
    }
    constexpr int64_t kRouteScoreWords = kA2MaxCubes * 2 * 32 * 2048;
    const int64_t query_words = shape.BatchHeads() * shape.blocks * kHeadDim / 2;
    const int64_t threshold_words = (shape.BatchHeads() * shape.blocks + 15) / 16 * 16;
    const int64_t moment_words = shape.BatchHeads() * shape.groups * 2 * kHeadDim;
    const int64_t prepare_bytes = 4 * (std::max(kRouteScoreWords, moment_words) + query_words + threshold_words);
    return prepare_bytes <= 64 * 1024 * 1024;
}

} // namespace sol_attn

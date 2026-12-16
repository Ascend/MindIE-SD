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

#ifndef EQBSA_EFF_ROWS_TILE_H
#define EQBSA_EFF_ROWS_TILE_H

#include <stdint.h>

namespace BsaKernelArch35 {
struct EffRowsTile {
    uint32_t start = 0;
    uint32_t length = 0;
};

__aicore__ inline uint32_t ValidPrefix(int32_t requested, uint32_t available) {
    return requested <= 0 ? 0U : (static_cast<uint32_t>(requested) < available ? requested : available);
}

template <class Rows>
__aicore__ inline EffRowsTile GetKvPrefix(Rows &rows, uint64_t base, int32_t index, uint32_t width, uint32_t seq) {
    uint64_t start = static_cast<uint64_t>(index) * width;
    if (index < 0 || start >= seq) {
        return {};
    }
    uint32_t remaining = seq - static_cast<uint32_t>(start);
    return {static_cast<uint32_t>(start),
        ValidPrefix(rows.GetValue(base + 2ULL * index + 1), remaining < width ? remaining : width)};
}

struct PackedKvTile {
    static constexpr uint32_t PAIR_ROWS = 64; // Two independent E8M0 groups along KV.
    static constexpr uint32_t MAX_PAIRS = 512 / PAIR_ROWS;

    __aicore__ static inline uint32_t PairCount(uint32_t rows) { return (rows + PAIR_ROWS - 1) / PAIR_ROWS; }

    struct Segment {
        uint32_t srcStart; // Token offset in the original KV sequence.
        uint32_t dstStart; // Token offset in the packed tile.
        uint32_t validRows;

        __aicore__ inline EffRowsTile Padding() const {
            return {dstStart + validRows, PairCount(validRows) * PAIR_ROWS - validRows};
        }

        // Intersect with a QK L1 window and express the destination relative to that window.
        __aicore__ inline Segment InWindow(uint32_t start, uint32_t width) const {
            uint32_t first = dstStart > start ? dstStart : start;
            uint32_t end = dstStart + validRows;
            uint32_t last = end < start + width ? end : start + width;
            if (first >= last) {
                return {};
            }
            return {srcStart + (first - dstStart), first - start, last - first};
        }
    };

    // Each segment starts at a scale-pair boundary and occupies at least one pair.
    Segment segments[MAX_PAIRS];
    uint32_t segmentCount = 0;
    uint32_t packedWidth = 0; // Includes holes through the last occupied pair.
    bool hasHoles = false;

    __aicore__ inline void Reset() {
        segmentCount = 0;
        packedWidth = 0;
        hasHoles = false;
    }

    __aicore__ inline void Append(EffRowsTile prefix, uint32_t /*pairs*/) {
        segments[segmentCount++] = {prefix.start, packedWidth, prefix.length};
    }

    // Adjacent valid prefixes in packed P can share a copy even if they came from different GM blocks.
    __aicore__ inline EffRowsTile NextValidRun(uint32_t &i) const {
        const uint32_t start = segments[i].dstStart;
        uint32_t end;
        do {
            const auto &segment = segments[i++];
            end = segment.dstStart + segment.validRows;
        } while (i < segmentCount && end == segments[i].dstStart);
        return {start, end - start};
    }
};

// AIV-local metadata collected while masking S. Each nibble counts live 16-column groups in one pair.
struct SoftmaxGroups {
    static constexpr uint32_t GROUP_COLUMNS = 16;
    uint32_t pairCounts = 0x44444444U;
    uint32_t totalEmpty = 0;

    __aicore__ inline void AddPadding(uint32_t begin, uint32_t end) {
        // A packed gap ends on a pair boundary. Keep any partially valid 16-column group.
        const uint32_t emptyGroups = (end - begin) / GROUP_COLUMNS;
        const uint32_t pair = (end - 1) / PackedKvTile::PAIR_ROWS;
        pairCounts -= emptyGroups << (4 * pair);
        totalEmpty += emptyGroups;
    }

    __aicore__ inline bool ShouldSkip() const { return totalEmpty != 0; }
};

struct EffRowsCursor {
    uint32_t index = 0;
    EffRowsTile pending{};

    template <class Indices, class Rows>
    __aicore__ inline bool EnsurePending(
        Indices &indices, Rows &rows, uint64_t base, uint32_t count, uint32_t width, uint32_t seq) {
        while (pending.length == 0 && index < count) {
            pending = GetKvPrefix(rows, base, indices.GetValue(index++), width, seq);
        }
        return pending.length != 0;
    }

    template <class Indices, class Rows>
    __aicore__ inline EffRowsTile Next(
        Indices &indices, Rows &rows, uint64_t base, uint32_t count, uint32_t width, uint32_t seq, uint32_t tileWidth) {
        EnsurePending(indices, rows, base, count, width, seq);
        uint32_t length = pending.length < tileWidth ? pending.length : tileWidth;
        EffRowsTile tile{pending.start, length};
        pending.start += length;
        pending.length -= length;
        return tile;
    }

    template <class Tile, class Indices, class Rows>
    __aicore__ inline void Pack(Tile &packed, Indices &indices, Rows &rows, uint64_t base, uint32_t count,
        uint32_t width, uint32_t seq, uint32_t tileWidth) {
        packed.Reset();
        constexpr uint32_t maxWidth = PackedKvTile::MAX_PAIRS * PackedKvTile::PAIR_ROWS;
        uint32_t limit = tileWidth < maxWidth ? tileWidth : maxWidth;
        while (packed.packedWidth < limit) {
            auto prefix = Next(indices, rows, base, count, width, seq, limit - packed.packedWidth);
            if (prefix.length == 0) {
                break;
            }
            const uint32_t pairs = PackedKvTile::PairCount(prefix.length);
            packed.Append(prefix, pairs);
            const uint32_t alignedRows = pairs * PackedKvTile::PAIR_ROWS;
            packed.packedWidth += alignedRows;
            packed.hasHoles |= alignedRows != prefix.length;
        }
    }
};
}

#endif

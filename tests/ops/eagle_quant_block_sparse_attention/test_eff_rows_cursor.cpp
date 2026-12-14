#include <algorithm>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <type_traits>
#include <vector>

#define __aicore__
#include "../../../csrc/ops/eagle_quant_block_sparse_attention/op_kernel/arch35/packed_v_scale.h"

struct Values {
    std::vector<int32_t> data;
    uint32_t reads = 0;
    int32_t GetValue(uint64_t index) {
        ++reads;
        return data.at(index);
    }
};

using namespace BsaKernelArch35;

// Compare packed segments with scanning the same selected prefixes one aligned scale pair at a time.
template <bool mergeAdjacent>
void CheckPackedGroups(Values &selected, Values &prefixes, uint32_t width, uint32_t seq, uint32_t tileWidth) {
    EffRowsCursor segments{}, groups{};
    std::conditional_t<mergeAdjacent, PackedMxKvTile, PackedKvTile> tile;
    while (true) {
        segments.Pack(tile, selected, prefixes, 0, selected.data.size(), width, seq, tileWidth);
        SoftmaxGroups softmaxGroups{};
        uint32_t expectedEmptyGroups = 0;
        uint32_t dst = 0;
        bool hasHoles = false;
        std::vector<bool> valid(tile.packedWidth, false);
        for (uint32_t i = 0; i < tile.segmentCount; ++i) {
            const auto &s = tile.segments[i];
            assert(s.dstStart == dst && s.validRows > 0);
            const uint32_t begin = s.dstStart + s.validRows;
            const uint32_t end = i + 1 < tile.segmentCount ? tile.segments[i + 1].dstStart : tile.packedWidth;
            const auto gap = s.Padding();
            assert(gap.start == begin && gap.length == end - begin);
            if (begin < end) {
                softmaxGroups.AddPadding(begin, end);
            }
            for (uint32_t row = 0; row < s.validRows; row += 64) {
                auto group = groups.Next(selected, prefixes, 0, selected.data.size(), width, seq, 64);
                const uint32_t groupsToRun = (softmaxGroups.pairCounts >> (4 * (dst / 64))) & 0xfU;
                assert(groupsToRun == (group.length + 15) / 16);
                std::fill_n(valid.begin() + dst, group.length, true);
                expectedEmptyGroups += 4 - (group.length + 15) / 16;
                assert(group.start == s.srcStart + row && group.length == std::min(64U, s.validRows - row));
                assert(group.start % 64 == 0);
                hasHoles |= group.length < 64;
                dst += 64;
            }
        }
        assert(softmaxGroups.ShouldSkip() == (expectedEmptyGroups != 0));
        assert(tile.packedWidth == dst && dst <= tileWidth && tile.hasHoles == hasHoles);
        std::vector<bool> copied(dst, false);
        uint32_t previousEnd = 0;
        for (uint32_t i = 0; i < tile.segmentCount;) {
            const auto run = tile.NextValidRun(i);
            assert(run.length > 0 && run.start + run.length <= dst);
            assert(previousEnd == 0 ? run.start == 0 : previousEnd < run.start);
            std::fill_n(copied.begin() + run.start, run.length, true);
            previousEnd = run.start + run.length;
        }
        assert(copied == valid);
        if (dst < tileWidth) {
            assert(groups.Next(selected, prefixes, 0, selected.data.size(), width, seq, 64).length == 0);
            segments.Pack(tile, selected, prefixes, 0, selected.data.size(), width, seq, tileWidth);
            assert(tile.segmentCount == 0);
            if constexpr (mergeAdjacent) {
                assert(tile.vScales.count == 0);
            }
            break;
        }
    }
}

void CheckPrefixLookahead(std::initializer_list<int32_t> lengths, uint32_t blockWidth, uint32_t seq,
    std::initializer_list<uint32_t> expectedWidths) {
    const uint32_t count = static_cast<uint32_t>(lengths.size());
    Values selected{std::vector<int32_t>(count)}, rows{};
    std::iota(selected.data.begin(), selected.data.end(), 0);
    for (int32_t length : lengths) {
        rows.data.insert(rows.data.end(), {0, length});
    }
    EffRowsCursor cursor{};
    auto expected = expectedWidths.begin();
    PackedKvTile tile;
    while (cursor.EnsurePending(selected, rows, 0, count, blockWidth, seq)) {
        assert(expected != expectedWidths.end());
        cursor.Pack(tile, selected, rows, 0, count, blockWidth, seq, 512);
        assert(tile.packedWidth == *expected);
        ++expected;
        bool hasNext = cursor.EnsurePending(selected, rows, 0, count, blockWidth, seq);
        assert(hasNext == (expected != expectedWidths.end()));
    }
    assert(expected == expectedWidths.end());
    assert(selected.reads == count);
    assert(rows.reads == std::min(count, (seq + blockWidth - 1) / blockWidth));
}

void CheckMergedKvSegments() {
    Values selected{{0, 1, 2, 3, 4, 6}};
    Values rows{{0, 64, 0, 128, 0, 64, 0, 128, 0, 64, 0, 128, 0, 64}};
    EffRowsCursor cube{}, vec{};
    PackedMxKvTile tile;
    cube.Pack(tile, selected, rows, 0, 6, 128, 896, 512);
    PackedKvTile original;
    vec.Pack(original, selected, rows, 0, 6, 128, 896, 512);
    assert(tile.segmentCount == 4 && original.segmentCount == 6);
    assert(tile.packedWidth == 512 && tile.packedWidth == original.packedWidth);
    assert(!tile.hasHoles && !original.hasHoles);
    const PackedKvTile::Segment expected[] = {{0, 0, 64}, {128, 64, 192}, {384, 256, 192}, {768, 448, 64}};
    for (uint32_t i = 0; i < tile.segmentCount; ++i) {
        const auto &s = tile.segments[i];
        assert(s.srcStart == expected[i].srcStart && s.dstStart == expected[i].dstStart &&
            s.validRows == expected[i].validRows);
    }
    CheckPackedGroups<true>(selected, rows, 128, 896, 512);
    // A clipped physical tail ends a merged segment and still owns its padding.
    CheckPackedGroups<true>(selected, rows, 128, 256 + 37, 512);
    // One full tile of adjacent blocks, followed by a second tile with a short physical tail.
    Values consecutive{{0, 1, 2, 3, 4}}, fullRows{std::vector<int32_t>(10, 128)};
    EffRowsCursor cursor{};
    PackedMxKvTile first, tail;
    cursor.Pack(first, consecutive, fullRows, 0, 5, 128, 549, 512);
    cursor.Pack(tail, consecutive, fullRows, 0, 5, 128, 549, 512);
    assert(first.segmentCount == 1 && first.segments[0].validRows == 512 && !first.hasHoles);
    assert(tail.segmentCount == 1 && tail.segments[0].srcStart == 512 && tail.segments[0].dstStart == 0 &&
        tail.segments[0].validRows == 37 && tail.packedWidth == 64 && tail.hasHoles);
}

int main() {
    CheckMergedKvSegments();
    SoftmaxGroups gaps{};
    assert(!gaps.ShouldSkip());
    gaps.AddPadding(49, 64); // Partial group only.
    assert(!gaps.ShouldSkip());
    gaps.AddPadding(112, 128); // First complete empty group.
    assert(gaps.ShouldSkip());
    gaps.AddPadding(175, 192); // Second complete group in another pair.
    assert(gaps.ShouldSkip() && gaps.pairCounts == 0x44444334U);
    SoftmaxGroups tail{};
    tail.AddPadding(480, 512); // Two complete groups in the last pair.
    assert(tail.ShouldSkip() && tail.pairCounts == 0x24444444U);
    CheckPrefixLookahead({}, 128, 0, {});
    CheckPrefixLookahead({0, -1, 0}, 128, 384, {});
    CheckPrefixLookahead({128, 97, 65, 128, 0}, 128, 640, {512});
    CheckPrefixLookahead({128, 97, 65, 128, 0, 83}, 128, 768, {512, 128});
    CheckPrefixLookahead({0, 128, 128}, 128, 145, {64});
    CheckPrefixLookahead({577, 0, 577, 577}, 640, 2560, {512, 512, 512, 384});
    Values chosen{{0, 2}};
    Values sizes{{0, 17, 0, 0, 0, 33}};
    EffRowsCursor example{};
    PackedKvTile packed;
    example.Pack(packed, chosen, sizes, 0, 2, 128, 384, 512);
    assert(packed.segmentCount == 2 && packed.packedWidth == 128 && packed.hasHoles);
    const auto &second = packed.segments[1];
    assert(second.dstStart == 64 && second.srcStart == 256 && second.validRows == 33);
    Values sixteen{std::vector<int32_t>(16)}, shortRows{std::vector<int32_t>(32, 1)};
    std::iota(sixteen.data.begin(), sixteen.data.end(), 0);
    EffRowsCursor full{};
    for (int i = 0; i < 2; ++i) {
        full.Pack(packed, sixteen, shortRows, 0, 16, 128, 2048, 512);
        assert(packed.segmentCount == 8);
    }
    Values indices{{0, 2, 1, 3, 4}};
    Values rows{{0, 0, 0, 0, 0, 37, 0, -1, 0, 513, 0, 900, 0, 500}};
    EffRowsCursor cursor{};
    for (auto expected : {EffRowsTile{0, 37}, EffRowsTile{1536, 512}, EffRowsTile{2048, 1}, EffRowsTile{2304, 9}}) {
        auto tile = cursor.Next(indices, rows, 4, 5, 768, 2313, 512);
        assert(tile.start == expected.start && tile.length == expected.length);
    }
    assert(cursor.Next(indices, rows, 4, 5, 768, 2313, 512).length == 0);
    assert(cursor.Next(indices, rows, 4, 5, 768, 2313, 512).length == 0);
    for (int32_t width : {128, 384, 640}) {
        for (int32_t length :
            {-1, 0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 511, 512, 513, 800}) {
            Values selected{{3, 0, 2, 9, -1}};
            Values prefixes{{0, length, 0, 0, 0, length + 3, 0, length}};
            int32_t seq = width * 3 + 17;
            for (uint32_t tileWidth : {128U, 512U}) {
                CheckPackedGroups<false>(selected, prefixes, width, seq, tileWidth);
                CheckPackedGroups<true>(selected, prefixes, width, seq, tileWidth);
            }
            std::vector<uint32_t> expected, actual;
            for (int32_t block : selected.data) {
                if (block < 0 || block * width >= seq) {
                    continue;
                }
                for (int32_t row = 0; row < width && block * width + row < seq; ++row) {
                    if (row < prefixes.data[block * 2 + 1]) {
                        expected.push_back(block * width + row);
                    }
                }
            }
            EffRowsCursor tiles{};
            while (true) {
                auto tile = tiles.Next(selected, prefixes, 0, selected.data.size(), width, seq, 512);
                if (tile.length == 0) {
                    break;
                }
                assert(tile.start % 64 == 0 && tile.length <= 512);
                for (uint32_t row = 0; row < tile.length; ++row) {
                    actual.push_back(tile.start + row);
                }
            }
            assert(actual == expected);
        }
    }
}

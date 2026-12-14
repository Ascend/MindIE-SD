// Exercise the same V-scale DMA plan as the AIC without an Ascend device.
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#include "../../../csrc/ops/eagle_quant_block_sparse_attention/op_kernel/arch35/packed_v_scale.h"

using namespace BsaKernelArch35;

// Scatter GM [pair, head, D, 2] to L1 [D/16, 8, 16, 2] using the DMA runs.
// Independently look up the expected byte from each original token and channel.
void CheckLayout(const PackedMxKvTile &tile, uint32_t dim, uint32_t heads) {
    const uint32_t stride = heads * dim * 2;
    std::vector<uint8_t> gm(32 * stride);
    for (uint32_t i = 0; i < gm.size(); ++i) {
        gm[i] = static_cast<uint8_t>((i * 37 + i / 11) % 255);
    }
    const uint32_t headOffset = (heads - 1) * dim * 2;
    std::vector<uint8_t> l1(8 * dim * 2);
    const auto &plan = tile.vScales;
    uint32_t written = 0;
    for (uint32_t i = 0; i < plan.count;) {
        auto r = plan.Next(i, heads * dim);
        assert(r.dstPair == written && r.pairs > 0);
        for (uint32_t p = 0; p < r.pairs; ++p) {
            for (uint32_t d = 0; d < dim; ++d) {
                auto src = r.srcPair * stride + p * r.srcDValue * 2 + headOffset + 2 * d;
                auto dst = ((d / 16 * 8 + written + p) * 16 + d % 16) * 2;
                l1[dst] = gm.at(src);
                l1[dst + 1] = gm.at(src + 1);
            }
        }
        written += r.pairs;
    }
    assert(written * 64 == tile.packedWidth);
    for (uint32_t i = 0; i < tile.segmentCount; ++i) {
        const auto &s = tile.segments[i];
        // Check both scale bytes, including a half-pair outside the valid prefix.
        const uint32_t packedRows = (s.validRows + 63) / 64 * 64;
        for (uint32_t row = 0; row < packedRows; row += 32) {
            for (uint32_t d = 0; d < dim; ++d) {
                auto src = ((s.srcStart + row) / 64) * stride + headOffset + d * 2 + (s.srcStart + row) / 32 % 2;
                auto dst = (d / 16 * 8 + (s.dstStart + row) / 64) * 32 + (d % 16) * 2 + (s.dstStart + row) / 32 % 2;
                assert(l1.at(dst) == gm.at(src));
            }
        }
    }
}

struct Values {
    std::vector<int32_t> data;
    int32_t GetValue(uint64_t i) { return data.at(i); }
};

void Pack(PackedMxKvTile &tile, Values selected, Values rows, uint32_t width, uint32_t seq) {
    EffRowsCursor cursor{};
    cursor.Pack(tile, selected, rows, 0, selected.data.size(), width, seq, 512);
}

int main() {
    PackedMxKvTile tile;
    Pack(tile, {}, {}, 128, 0);
    assert(tile.vScales.count == 0);
    // Adjacent scale pairs form one burst, including pairs separated by holes in V.
    Pack(tile, {{0, 1, 2, 3}}, {{0, 128, 0, 97, 0, 128, 0, 97}}, 128, 512);
    assert(tile.vScales.count == 1 && tile.vScales.runs[0].pairs == 8);
    CheckLayout(tile, 128, 1);
    Pack(tile, {{0, 1, 2}}, {{0, 1, 0, 33, 0, 32}}, 128, 384);
    uint32_t i = 0;
    auto burst = tile.vScales.Next(i, 128);
    assert(i == 3 && burst.pairs == 3 && burst.srcDValue == 2 * 128);
    i = 0;
    assert(tile.vScales.Next(i, 32768).pairs == 1 && i == 1);
    CheckLayout(tile, 128, 3);
    // Consecutive pairs, skipped source blocks, and every possible low/high tail.
    for (int32_t first = 1; first <= 128; ++first) {
        for (int32_t second : {1, 17, 32, 33, 64, 65, 95, 96, 97, 128}) {
            for (int32_t block : {1, 4}) {
                Values rows{std::vector<int32_t>(2 * (block + 1))};
                rows.data[1] = first;
                rows.data[2 * block + 1] = second;
                Pack(tile, {{0, block}}, rows, 128, 640);
                CheckLayout(tile, 64, 1);
                CheckLayout(tile, 128, 3);
            }
        }
    }
}

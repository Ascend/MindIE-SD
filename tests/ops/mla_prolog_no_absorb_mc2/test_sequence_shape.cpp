// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <limits>
#include "sequence_shape.h"

using MlaCpPipeline::ResolveSequence;

int main() {
    int64_t waves = 0;
    int64_t valid = 0;
    constexpr int64_t unknown = ge::UNKNOWN_DIM;
    assert(ResolveSequence(unknown, 1, 0, waves, valid) && valid == unknown);
    assert(ResolveSequence(unknown, 40, 2, waves, valid) && valid == unknown);
    assert(ResolveSequence(3, unknown, 0, waves, valid) && valid == unknown);
    assert(ResolveSequence(3, 1, 0, waves, valid) && valid == 5 && waves == 1);
    assert(ResolveSequence(8704, 1024, -2, waves, valid) && valid == 17408 && waves == 2);
    assert(ResolveSequence(8192, 1024, 2, waves, valid) && valid == 17408 && waves == 2);
    assert(!ResolveSequence(1, 1, 0, waves, valid));
    assert(!ResolveSequence(3, 1, -2, waves, valid));
    assert(!ResolveSequence(3, 1, -1, waves, valid));
    assert(!ResolveSequence(3, 1025, 1, waves, valid));
    assert(!ResolveSequence(8193, 1, 1, waves, valid));
    assert(!ResolveSequence(8194, 1, 0, waves, valid));
    assert(!ResolveSequence(-2, 1, 0, waves, valid));
    assert(!ResolveSequence(std::numeric_limits<int64_t>::max(), 1, 0, waves, valid));
    assert(!ResolveSequence(3, std::numeric_limits<int64_t>::max(), 0, waves, valid));
    // CP2 fullmesh must never consume a different rank stride than it writes.
    for (uint32_t rows = 1; rows <= 8704; ++rows) {
        const uint64_t elements = static_cast<uint64_t>(rows) * 576;
        for (uint32_t requested = 1; requested <= 4; ++requested) {
            if (rows % requested != 0) {
                continue;
            }
            const auto a3 = MlaCpPipeline::PlanGather(rows, requested, true);
            assert(a3.waves == 1 && a3.strideElements == elements);
            const auto a2 = MlaCpPipeline::PlanGather(rows, requested, false);
            assert(a2.waves == requested || a2.waves == 1);
            assert(a2.strideElements >= elements && a2.strideElements - elements < 8192);
            assert(a2.strideElements % 8192 == 0);
            const auto chunkBytes = elements * 2 / a2.waves;
            // The last peer's last wave must fit in the receive workspace.
            const auto strideBytes = a2.strideElements * sizeof(uint16_t);
            assert(chunkBytes * a2.waves == elements * sizeof(uint16_t));
            assert(strideBytes + chunkBytes * a2.waves <= 2 * strideBytes);
            assert(chunkBytes <= std::numeric_limits<uint32_t>::max());
            for (uint64_t mib = 1; mib <= 32; ++mib) {
                const auto half = mib * 512 * 1024;
                assert(a2.waves == 1 || chunkBytes >= half || chunkBytes + 16384 < half);
            }
        }
    }
    assert(MlaCpPipeline::PlanGather(8190, 2, false).waves == 1);
    assert(MlaCpPipeline::PlanGather(2068, 2, false).waves == 2);
    assert(ResolveSequence(8704, 1024, 0, waves, valid) && waves == 1);
    assert(!ResolveSequence(8705, 1024, 0, waves, valid));
    assert(!ResolveSequence(8193, 1024, 1, waves, valid));
    return 0;
}

// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "full_tiling.h"
#include "graph/types.h"

namespace MlaCpPipeline {
// Zero encodes one joint wave. Negative rounds encode joint, positive rounds cached.
inline bool ResolveSequence(int64_t rows, int64_t prefix, int64_t rounds, int64_t &waves, int64_t &valid) {
    if (rounds < -2 || rounds == -1 || rounds > 4) {
        return false;
    }
    waves = rounds == 0 ? 1 : (rounds < 0 ? -rounds : rounds);
    const bool joint = rounds <= 0;
    constexpr int64_t maxLocal = kMaxRows / 2;
    const int64_t maxRows = maxLocal + (joint ? kMaxPrefix / 2 : 0);
    if (prefix != ge::UNKNOWN_DIM && (prefix < 1 || prefix > kMaxPrefix)) {
        return false;
    }
    if (rows != ge::UNKNOWN_DIM && (rows < (joint ? 2 : 1) || rows > maxRows || rows % waves != 0)) {
        return false;
    }
    // Unknown dimensions must not enter the arithmetic, even when only prefix parity matters.
    if (rows == ge::UNKNOWN_DIM || prefix == ge::UNKNOWN_DIM) {
        valid = ge::UNKNOWN_DIM;
        return true;
    }
    const int64_t local = rows - (joint ? (prefix + 1) / 2 : 0);
    if (local < 1 || local > maxLocal) {
        return false;
    }
    valid = prefix + 2 * local;
    return true;
}
struct GatherPlan {
    uint32_t waves;
    uint64_t strideElements;
};

// Called only after ResolveSequence has checked the dimensions and divisibility.
inline GatherPlan PlanGather(uint64_t rows, uint32_t waves, bool a3) {
    const uint64_t elements = rows * kPacked;
    if (a3) {
        // The 910_93 mesh executor places rank i at i * sendCount, ignoring the
        // larger per-rank stride between repeats. A single contiguous send is unambiguous.
        return {1, elements};
    }
    // CANN 9.3 A2 fullmesh offsets a rank by (strideBytes % 16 KiB).
    // Align only the receive stride. Never send padding or read it as KV.
    constexpr uint64_t copyAlign = 16 * 1024;
    constexpr uint64_t halfMiB = 512 * 1024;
    const uint64_t bytes = elements * sizeof(uint16_t);
    const uint64_t strideBytes = (bytes + copyAlign - 1) / copyAlign * copyAlign;
    // A2 adds another 16 KiB for the second half of a ping-pong window.
    // When that does not fit, the writer falls back but the reader does not.
    // Windows are configured in whole MiB. Cover every possible half-window
    // boundary without guessing the process group's effective buffer size.
    const uint64_t gap = halfMiB - (bytes / waves) % halfMiB;
    return {gap <= copyAlign ? 1U : waves, strideBytes / sizeof(uint16_t)};
}
} // namespace MlaCpPipeline

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace MlaCpPipeline {
inline constexpr uint16_t kQueryReady = 5;
inline constexpr uint32_t kQHidden = 2048;
inline constexpr uint32_t kQRank = 768;
inline constexpr uint32_t kHeads = 20;
inline constexpr uint32_t kHead = 256;
inline constexpr uint32_t kContent = 192;
inline constexpr uint32_t kRope = kHead - kContent;
inline constexpr uint32_t kLatent = 512;
inline constexpr uint32_t kPacked = kLatent + kRope;
inline constexpr uint32_t kWeightRows = kHeads * (kContent + kHead);
inline constexpr uint32_t kTileM = 128;
inline constexpr uint32_t kSlots = 2;
inline constexpr uint32_t kSlotElements = kTileM * kHead;
inline constexpr uint32_t kAlign = 256;
inline constexpr uint32_t kMaxRows = 16384;
inline constexpr uint32_t kMaxPrefix = 1024;
inline constexpr uint32_t kMaxValid = kMaxRows + kMaxPrefix;

constexpr uint32_t AlignRows(uint32_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
} // namespace MlaCpPipeline

struct KvInterval {
    uint32_t rows;
    uint32_t offset;
    uint32_t prefix;
    uint32_t valid;
    uint32_t padded;
    uint32_t writeEdges;
};

struct MlaPrologNoAbsorbMc2TilingData {
    Mc2InitTiling init;
    Mc2CcTiling collective;
    KvInterval interval;
    uint32_t rank;
    uint32_t rounds;
    uint64_t strideElements;
};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include <cstdint>

namespace MlaKvANorm {
inline constexpr uint32_t kHidden = 2048;
inline constexpr uint32_t kFrontLatent = 512;
inline constexpr uint32_t kRotary = 64;
inline constexpr uint32_t kPairs = kRotary / 2;
inline constexpr uint32_t kFrontPacked = kFrontLatent + kRotary;
inline constexpr uint32_t kFrontTileM = 64;
inline constexpr uint32_t kTileN = 256;
inline constexpr uint32_t kMaxRows = 8192;
} // namespace MlaKvANorm

struct MlaKvANormRopeTilingData {
    uint32_t rows;
};

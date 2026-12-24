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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_DMA_950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_DMA_950_H
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc_v2 {
namespace dma950 {
using namespace AscendC;
constexpr uint32_t UB_BLOCK_BYTES = 32;
// CANN 9.1/950 DataCopyPad Normal: blockLen and GM gap are BYTES;
// UB gap is 32-byte blocks. Never narrow the GM gap to DataCopyParams u16.
// Both head rows and RoPE cache rows occupy whole UB blocks; no padding is needed.
template <typename T>
__aicore__ inline void Load(const LocalTensor<T> &dst, const GlobalTensor<T> &src, uint16_t count, uint32_t bytes,
    uint64_t gmGapBytes, uint32_t ubGapBlocks) {
    DataCopyExtParams p{};
    p.blockCount = count;
    p.blockLen = bytes;
    p.srcStride = gmGapBytes;
    p.dstStride = ubGapBlocks;
    DataCopyPadExtParams<T> padding{};
    padding.isPad = false;
    DataCopyPad<T, PaddingMode::Normal>(dst, src, p, padding);
}

// Read one component of [outer, pitch, 3, D], taking 'inner' rows per outer slice.
// Loop strides are start-to-start bytes, unlike the block gaps accepted by Load.
template <typename T, uint32_t DIM>
__aicore__ inline void LoadComponent(const LocalTensor<T> &dst, const GlobalTensor<T> &src, uint16_t outer,
    uint16_t inner, uint64_t pitch, bool transpose) {
    constexpr uint32_t row = DIM * sizeof(T);
    if (outer == 1 || (!transpose && pitch == inner)) {
        Load(dst, src, outer * inner, row, 2 * row, 0);
        return;
    }
    if (inner == 1) {
        Load(dst, src, outer, row, (3 * pitch - 1) * row, 0);
        return;
    }
    const uint32_t gap = transpose ? (outer - 1) * row / UB_BLOCK_BYTES : 0;
    const uint32_t dstStep = transpose ? 1 : inner;
    // A contiguous view may start at a non-aligned storage offset. Loop mode requires 32-byte alignment.
    if (reinterpret_cast<uint64_t>(src.GetPhyAddr()) % UB_BLOCK_BYTES != 0) {
        for (uint16_t i = 0; i < outer; ++i) {
            Load(dst[i * dstStep * DIM], src[i * 3 * pitch * DIM], inner, row, 2 * row, gap);
        }
        return;
    }
    LoopModeParams loop{outer, 1, 3 * pitch * row, dstStep * row, 0, 0};
    SetLoopModePara(loop, DataCopyMVType::OUT_TO_UB);
    Load(dst, src, inner, row, 2 * row, gap);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
}

template <typename T>
__aicore__ inline void Store(const GlobalTensor<T> &dst, const LocalTensor<T> &src, uint16_t count, uint32_t bytes,
    uint32_t ubGapBlocks, uint64_t gmGapBytes) {
    DataCopyExtParams p{};
    p.blockCount = count;
    p.blockLen = bytes;
    p.srcStride = ubGapBlocks;
    p.dstStride = gmGapBytes;
    DataCopyPad<T, PaddingMode::Normal>(dst, src, p);
}
}
} // namespace eagle_snrc_v2::dma950
#endif
#endif

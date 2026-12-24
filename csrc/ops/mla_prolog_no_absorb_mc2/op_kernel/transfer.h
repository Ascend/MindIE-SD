// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace MlaTransfer {
// Width and gap count elements. Only the GM side is strided, in bytes.
// All row widths are multiples of 32 bytes, so UB rows need no padding.
template <typename T>
__aicore__ inline void Load(const AscendC::LocalTensor<T> &ub, const AscendC::GlobalTensor<T> &gm, uint32_t width,
    uint16_t rows = 1, uint32_t gap = 0) {
    const AscendC::DataCopyExtParams params(rows, width * sizeof(T), gap * sizeof(T), 0, 0);
    AscendC::DataCopyPad(ub, gm, params, AscendC::DataCopyPadExtParams<T>{false, 0, 0, static_cast<T>(0)});
}

template <typename T>
__aicore__ inline void Store(const AscendC::GlobalTensor<T> &gm, const AscendC::LocalTensor<T> &ub, uint32_t width,
    uint16_t rows = 1, uint32_t gap = 0) {
    const AscendC::DataCopyExtParams params(rows, width * sizeof(T), 0, gap * sizeof(T), 0);
    AscendC::DataCopyPad(gm, ub, params);
}
} // namespace MlaTransfer

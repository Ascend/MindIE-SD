/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef EPILOGUE_DISPATCH_POLICY_HPP
#define EPILOGUE_DISPATCH_POLICY_HPP

#include "../../attn_infra/base_defs.hpp"
#include "../../attn_infra/arch/arch.hpp"

namespace NpuArch::Epilogue {

enum class LseMode { NONE = 0, OUT_ONLY = 1, SINK = 2 };
enum class LseFormat { TN1 = 0, BNS1 = 1, BSN1 = 2 };
// For AtlasA2, FA Infer online Softmax
template <LseMode LSE_MODE_, typename SM_DTYPE_> struct EpilogueAtlasA2OnlineSoftmax {
    using ArchTag = Arch::AtlasA2;
    using IntermPrec = SM_DTYPE_;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

// For AtlasA2, FA Infer RescaleO
template <LseMode LSE_MODE_, typename SM_DTYPE_> struct EpilogueAtlasA2RescaleO {
    using ArchTag = Arch::AtlasA2;
    using IntermPrec = SM_DTYPE_;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

// For AtlasA5
struct EpilogueBsaMask2Idx {
    static constexpr uint32_t IO_STAGES = 2;
    using ArchTag = Arch::AtlasA5;
};

// Legacy mask2idx implementation retained for comparison and fallback.
struct EpilogueBsaMask2IdxV1 : EpilogueBsaMask2Idx {};

enum class QMode1Probability { APPROX = 4, SPLIT = 6 };

template <bool QK_MX, QMode1Probability MODE = QMode1Probability::APPROX> struct EpilogueOnlineSoftmaxBsaQMode {
    using ArchTag = Arch::AtlasA5;
};

using EpilogueOnlineSoftmaxBsaQMode1 = EpilogueOnlineSoftmaxBsaQMode<false>;
using EpilogueOnlineSoftmaxBsaQMode3 = EpilogueOnlineSoftmaxBsaQMode<true>;

enum class QMode2SoftmaxAlgo { APPROX, EXP };

template <QMode2SoftmaxAlgo ALGO = QMode2SoftmaxAlgo::APPROX> struct EpilogueOnlineSoftmaxBsaQMode2 {
    static constexpr QMode2SoftmaxAlgo SOFTMAX_ALGO = ALGO;
    using ArchTag = Arch::AtlasA5;
};

template <class Scaling, LseMode LSE_MODE_, LseFormat LSE_FORMAT_, bool Q_IS_TND_> struct EpilogueAtlasA5BsaRescaleO {
    static constexpr LseMode LSE_MODE = LSE_MODE_;
    static constexpr LseFormat LSE_FORMAT = LSE_FORMAT_;
    static constexpr bool Q_IS_TND = Q_IS_TND_;
    using ArchTag = Arch::AtlasA5;
};

template <LseMode LSE_MODE_ = LseMode::NONE> struct EpilogueAtlasA5BsaQMode2RescaleO {
    static constexpr LseMode LSE_MODE = LSE_MODE_;
    using ArchTag = Arch::AtlasA5;
};

} // namespace NpuArch::Epilogue

#endif // EPILOGUE_DISPATCH_POLICY_HPP

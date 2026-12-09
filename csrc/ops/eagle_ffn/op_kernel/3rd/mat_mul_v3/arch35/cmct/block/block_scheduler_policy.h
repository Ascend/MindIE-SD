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

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file block_scheduler_policy.h
 * \brief
 */

#pragma once

namespace Cmct {
namespace Gemm {

// FULL_LOAD_MODE_表示全载模式 0: 非全载 2：B全载
template <uint64_t FULL_LOAD_MODE_ = 0> struct BuiltInAswtScheduler {
    static constexpr uint64_t FULL_LOAD_MODE = FULL_LOAD_MODE_;
};
struct BuiltInStreamKScheduler {};
struct BuiltInIterBatchScheduler {};
struct BuiltInMergeBatchScheduler {};
struct BuiltInBatchMatmulToMulScheduler {};
struct IterateKScheduler {};
struct QuantIterateKScheduler {};
template <uint64_t fullLoadMode = 0> struct QuantBatchMatmulV3Scheduler {
    static constexpr uint64_t FULL_LOAD_MODE = fullLoadMode;
};
struct BuiltInFlatQuantScheduler {};
struct BuiltInRotateQuantScheduler {};
struct BuiltInMulScheduler {};
struct BuiltInVectorScheduler {};
} // namespace Gemm
} // namespace Cmct

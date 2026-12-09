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

/* !
 * \file matmul_v3_basic_streamk_tiling.h
 * \brief
 */
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include "matmul_v3_base_tiling_advanced.h"
#include "graph/ge_error_codes.h"
#include "matmul_tiling_cfg.h"
#include "../../../op_kernel/arch35/mat_mul_v3_tiling_key_public.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
namespace matmul_v3_advanced {
class MatMulV3BasicStreamKTiling : public MatMulV3BaseTiling {
  public:
    MatMulV3BasicStreamKTiling(gert::TilingContext *context, MatMulTilingCfg &cfg)
        : MatMulV3BaseTiling(context, cfg) {};

    ~MatMulV3BasicStreamKTiling() override {};

  protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    std::vector<size_t> GetWorkspaceSize() const override;

    ge::graphStatus GetTilingData(TilingResult &tiling) const override;

  private:
    bool CheckStreamKSKTiling() const;

    bool CheckStreamKDPSKTiling() const;

    MatMulV3L0C2Out GetL0C2OutFlag() const;

    uint64_t mCnt_{1};
    uint64_t nCnt_{1};
    uint64_t totalMNCnt_{1};
    MatMulV3L0C2Out l0C2Out_{MatMulV3L0C2Out::ON_THE_FLY};
};
} // namespace matmul_v3_advanced
} // namespace optiling

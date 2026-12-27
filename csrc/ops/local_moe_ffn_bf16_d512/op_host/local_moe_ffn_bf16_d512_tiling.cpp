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

#include <algorithm>
#include <cstdint>
#include <limits>
#include "local_moe_ffn_bf16_d512_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
namespace {
constexpr uint32_t kMaxGroups = 32;
constexpr uint64_t kDynUBufSizeBytes = 221184;
constexpr size_t kNumAttrs = 30;
constexpr int32_t kDimAlign = 256;

bool ReadInt32Attr(const gert::RuntimeAttrs *attrs, size_t idx, int32_t &out) {
    const int64_t *ptr = attrs->GetAttrPointer<int64_t>(idx);
    if (ptr == nullptr || *ptr < 0 || *ptr > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(*ptr);
    return true;
}

bool CheckedAddSize(size_t a, size_t b, size_t &out) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool CheckedMulSize(size_t a, size_t b, size_t &out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    const uint32_t coreNum = std::min(ascendcPlatform.GetCoreNumAic(), ascendcPlatform.GetCoreNumAiv() / 2);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    int32_t vals[kNumAttrs];
    for (size_t i = 0; i < kNumAttrs; ++i) {
        if (!ReadInt32Attr(attrs, i, vals[i])) {
            return ge::GRAPH_FAILED;
        }
    }

    const int32_t G = vals[0];
    const int32_t V = vals[1];
    const int32_t G2_tile_m = vals[2];
    const int32_t G2_hrows = vals[3];
    const int32_t H = vals[4];
    const int32_t S = vals[5];
    const int32_t E_per_h = vals[6];
    const int32_t Eh_pad = vals[7];
    const int32_t VH = vals[8];
    const int32_t E_pad = vals[9];
    const int32_t S_topk = vals[10];
    const int32_t S_pad_topk = vals[11];
    const int32_t N_cap = vals[12];
    const int32_t T_cap = vals[13];
    const int32_t H_dhead = vals[14];
    const int32_t R = vals[15];
    const int32_t E = vals[16];
    const int32_t M_sh = vals[17];
    const int32_t M_sh_buf = vals[18];
    const int32_t M0 = vals[19];
    const int32_t M1 = vals[20];
    const int32_t M2 = vals[21];
    const int32_t M_max = vals[22];
    const int32_t SH_WS_SLOTS = vals[23];
    const int32_t has_mod = vals[24];
    const int32_t sh_predrain_waves = vals[25];
    const int32_t D_expert = vals[26];
    const int32_t D_hidden_sh = vals[27];
    const int32_t D_inter_sh = vals[28];
    const int32_t Sh_fc1_rows = vals[29];

    if (D_expert < kDimAlign || (D_expert % kDimAlign) != 0 || D_hidden_sh < kDimAlign ||
        (D_hidden_sh % kDimAlign) != 0 || D_inter_sh < kDimAlign || (D_inter_sh % kDimAlign) != 0 ||
        D_inter_sh > std::numeric_limits<int32_t>::max() / 2 || Sh_fc1_rows != 2 * D_inter_sh) {
        return ge::GRAPH_FAILED;
    }

    if (coreNum == 0 || G <= 0 || static_cast<uint32_t>(G) > coreNum || static_cast<uint32_t>(G) > kMaxGroups ||
        V != 2 * G || H <= 0 || S <= 0 || M_sh < 0 || M_sh_buf <= 0 || sh_predrain_waves < 0) {
        return ge::GRAPH_FAILED;
    }

    LocalMoeFfnBf16D512TilingData tiling;
    tiling.set_G(G);
    tiling.set_V(V);
    tiling.set_G2_tile_m(G2_tile_m);
    tiling.set_G2_hrows(G2_hrows);
    tiling.set_H(H);
    tiling.set_S(S);
    tiling.set_E_per_h(E_per_h);
    tiling.set_Eh_pad(Eh_pad);
    tiling.set_VH(VH);
    tiling.set_E_pad(E_pad);
    tiling.set_S_topk(S_topk);
    tiling.set_S_pad_topk(S_pad_topk);
    tiling.set_N_cap(N_cap);
    tiling.set_T_cap(T_cap);
    tiling.set_H_dhead(H_dhead);
    tiling.set_R(R);
    tiling.set_E(E);
    tiling.set_M_sh(M_sh);
    tiling.set_M_sh_buf(M_sh_buf);
    tiling.set_M0(M0);
    tiling.set_M1(M1);
    tiling.set_M2(M2);
    tiling.set_M_max(M_max);
    tiling.set_SH_WS_SLOTS(SH_WS_SLOTS);
    tiling.set_has_mod(has_mod);
    tiling.set_sh_predrain_waves(sh_predrain_waves);
    tiling.set_D_expert(D_expert);
    tiling.set_D_hidden_sh(D_hidden_sh);
    tiling.set_D_inter_sh(D_inter_sh);
    tiling.set_Sh_fc1_rows(Sh_fc1_rows);

    if (context->GetRawTilingData()->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }

    // Exact workspace footprint matching local_moe_ffn_bf16_d512_{cube,vec}.h:
    //   x_ws:           G2_tile_m * 512 * 2
    //   h_ws:           G2_hrows * 128 * 2
    //   head_done:      256 * 4 (1024 B)
    //   local_hist:     VH * Eh_pad * 4
    //   core_base:      VH * Eh_pad * 4
    //   expert_counts:  H * Eh_pad * 4
    //   expert_offsets: H * Eh_pad * 4
    //   tile_base_ws:   H * Eh_pad * 4
    size_t t0 = 0;
    size_t t1 = 0;
    size_t t2 = 1024U;
    size_t t3 = 0;
    size_t t4 = 0;
    size_t userWorkspaceSize = 0;
    if (!CheckedMulSize(static_cast<size_t>(G2_tile_m), 512U * 2U, t0) ||
        !CheckedMulSize(static_cast<size_t>(G2_hrows), 128U * 2U, t1) ||
        !CheckedMulSize(static_cast<size_t>(VH), static_cast<size_t>(Eh_pad), t3) || !CheckedMulSize(t3, 2U * 4U, t3) ||
        !CheckedMulSize(static_cast<size_t>(H), static_cast<size_t>(Eh_pad), t4) || !CheckedMulSize(t4, 3U * 4U, t4)) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckedAddSize(t0, t1, userWorkspaceSize) || !CheckedAddSize(userWorkspaceSize, t2, userWorkspaceSize) ||
        !CheckedAddSize(userWorkspaceSize, t3, userWorkspaceSize) ||
        !CheckedAddSize(userWorkspaceSize, t4, userWorkspaceSize)) {
        return ge::GRAPH_FAILED;
    }

    const size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t totalWorkspace = 0;
    if (!CheckedAddSize(userWorkspaceSize, sysWorkspaceSize, totalWorkspace)) {
        return ge::GRAPH_FAILED;
    }

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = totalWorkspace;

    context->SetBlockDim(static_cast<uint32_t>(G));
    if (context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetDynUBufSize(kDynUBufSizeBytes);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(LocalMoeFfnBf16D512).Tiling(TilingFunc);
} // namespace optiling

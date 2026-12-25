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

#include "register/op_def_registry.h"

namespace ops {
class LocalMoeFfnBf16 : public OpDef {
  public:
    explicit LocalMoeFfnBf16(const char *name) : OpDef(name) {
        this->Input("x_flat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("topk_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("topk_probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        for (const char *weight :
            {"w_gate", "w_up", "w_down", "x_shared", "w_sh_fc1", "w_sh_fc2", "w_mod_fc1", "w_mod_fc2"}) {
            this->Input(weight)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }

        for (const char *bf16Out : {"sorted_output", "sh_ws"}) {
            this->Output(bf16Out)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char *i32Out :
            {"bucket_e", "bucket_row", "sorted_token_row", "row_to_sorted_pos", "tile_sched", "meta_out"}) {
            this->Output(i32Out)
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char *finalOut : {"out_routed", "out_shared"}) {
            this->Output(finalOut)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }

        for (const char *attrName : {"G", "V", "G2_tile_m", "G4_2tile_m", "G2_hrows", "H", "S", "E_per_h", "Eh_pad",
                 "VH", "E_pad", "S_six", "S_pad_six", "B_cap", "N_cap", "T_cap", "H_dhead", "R", "E", "M_sh", "M0",
                 "M1", "M2", "M_max", "SH_WS_SLOTS", "has_mod"}) {
            this->Attr(attrName).AttrType(REQUIRED).Int(0);
        }

        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(LocalMoeFfnBf16);
} // namespace ops

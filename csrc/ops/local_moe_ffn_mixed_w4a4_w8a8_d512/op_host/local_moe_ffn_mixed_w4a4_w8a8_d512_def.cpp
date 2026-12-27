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
class LocalMoeFfnMixedW4a4W8a8D512 : public OpDef {
  public:
    explicit LocalMoeFfnMixedW4a4W8a8D512(const char *name) : OpDef(name) {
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
        for (const char *routedWeight : {"w_gate_q", "w_gate_s", "w_up_q", "w_up_s", "w_down_q", "w_down_s"}) {
            this->Input(routedWeight)
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("x_shared")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        for (const char *sharedWeight : {"w_sh_fc1_q", "w_sh_fc1_s", "w_sh_fc2_q", "w_sh_fc2_s", "w_mod_fc1_q",
                 "w_mod_fc1_s", "w_mod_fc2_q", "w_mod_fc2_s"}) {
            this->Input(sharedWeight)
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }

        this->Output("sorted_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        for (const char *u8Out : {"sh_h_ws", "sh_scale_ws", "x_shared_e4m3", "x_shared_scale"}) {
            this->Output(u8Out)
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char *i32Out : {"sorted_token_row", "row_to_sorted_pos", "tile_sched", "meta_out"}) {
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

        for (const char *attrName : {"G", "V", "G2_tile_m", "G2_hrows", "H", "S", "E_per_h", "Eh_pad", "VH", "E_pad",
                 "S_topk", "S_pad_topk", "N_cap", "T_cap", "H_dhead", "R", "E", "M_sh", "M_sh_buf", "M0", "M1", "M2",
                 "M_max", "SH_H_SLOTS", "has_mod", "sh_predrain_waves"}) {
            this->Attr(attrName).AttrType(REQUIRED).Int(0);
        }

        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(LocalMoeFfnMixedW4a4W8a8D512);
} // namespace ops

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
class MindieMoeGatingTopK : public OpDef {
  public:
    explicit MindieMoeGatingTopK(const char *name) : OpDef(name) {
        for (const char *bf16In : {"x_heads", "gate_hi", "gate_lo"}) {
            this->Input(bf16In)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("expert_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("topk_probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("topk_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        for (const char *intAttr : {"G", "S", "H", "D", "E", "K", "has_gate_lo", "has_bias", "route_norm"}) {
            this->Attr(intAttr).AttrType(REQUIRED).Int(0);
        }
        this->Attr("route_scale").AttrType(REQUIRED).Float(0.0f);
        this->Attr("norm_eps").AttrType(REQUIRED).Float(0.0f);

        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(MindieMoeGatingTopK);
} // namespace ops

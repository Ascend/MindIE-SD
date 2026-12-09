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
class EagleRmsNormIndexedScaleShift : public OpDef {
  public:
    explicit EagleRmsNormIndexedScaleShift(const char *name) : OpDef(name) {
        struct InputSpec {
            const char *name;
            ge::DataType typeWithInt32Index;
            ge::DataType typeWithInt64Index;
            bool ignoreContiguous;
        };
        constexpr InputSpec inputs[] = {
            {"x", ge::DT_BF16, ge::DT_BF16, true},
            {"weight", ge::DT_BF16, ge::DT_BF16, false},
            {"shift", ge::DT_BF16, ge::DT_BF16, false},
            {"scale", ge::DT_BF16, ge::DT_BF16, false},
            {"indices", ge::DT_INT32, ge::DT_INT64, false},
        };
        for (const auto &spec : inputs) {
            auto &input = this->Input(spec.name);
            input.ParamType(REQUIRED)
                .DataType({spec.typeWithInt32Index, spec.typeWithInt64Index})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
            if (spec.ignoreContiguous) {
                input.IgnoreContiguous();
            }
        }
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-6f);
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(EagleRmsNormIndexedScaleShift);
} // namespace ops

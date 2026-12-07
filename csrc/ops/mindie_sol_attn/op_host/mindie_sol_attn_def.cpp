// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

#include "register/op_def_registry.h"

#include <initializer_list>

namespace ops {
class MindieSolAttn : public OpDef {
  public:
    explicit MindieSolAttn(const char *name) : OpDef(name) {
        for (const char *input : {"q", "k", "v"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        AddOutput("out", ge::DT_BF16);
        AddOutput("lse", ge::DT_FLOAT);

        this->Attr("sink_begin").AttrType(REQUIRED).Int(0);
        this->Attr("sink_end").AttrType(REQUIRED).Int(0);
        this->Attr("scale").AttrType(REQUIRED).Float(0);
        this->Attr("tau").AttrType(REQUIRED).Float(0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend950", config);
    }

  private:
    void AddOutput(const char *name, ge::DataType dtype) {
        this->Output(name)
            .ParamType(REQUIRED)
            .DataType({dtype})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
    }
};

OP_ADD(MindieSolAttn);
} // namespace ops

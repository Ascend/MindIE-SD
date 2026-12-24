// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "register/op_def_registry.h"
namespace ops {
class MlaPrologNoAbsorbMc2 : public OpDef {
  public:
    explicit MlaPrologNoAbsorbMc2(const char *opName) : OpDef(opName) {
        const auto input = [this](const char *name, ge::DataType type) {
            Input(name)
                .ParamType(REQUIRED)
                .DataType({type})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        };
        input("hidden", ge::DT_BF16);
        input("weight_kv_a", ge::DT_BF16);
        input("cos", ge::DT_FLOAT);
        input("sin", ge::DT_FLOAT);
        for (const auto *name :
            {"gamma_kv", "weight_kv_b", "prefix_k", "prefix_v", "weight_q_a", "weight_q_b", "gamma_q"}) {
            input(name, ge::DT_BF16);
        }
        Output("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Output("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Output("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Attr("group").AttrType(REQUIRED).String();
        Attr("rank").AttrType(REQUIRED).Int();
        Attr("rounds").AttrType(REQUIRED).Int();
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true).ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");
        AICore().AddConfig("ascend910b", config).AddConfig("ascend910_93", config);
        MC2().HcclGroup("group");
    }
};
OP_ADD(MlaPrologNoAbsorbMc2);
} // namespace ops

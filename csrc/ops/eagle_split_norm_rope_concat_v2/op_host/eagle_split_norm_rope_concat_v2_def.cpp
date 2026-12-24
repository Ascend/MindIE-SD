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

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class EagleSplitNormRopeConcatV2 : public OpDef {
  public:
    explicit EagleSplitNormRopeConcatV2(const char *name) : OpDef(name) {
        std::vector<ge::DataType> data = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16};
        auto weight = data;
        std::vector<ge::DataType> phase = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
        std::vector<ge::DataType> tokens(data.size(), ge::DT_INT32);
        auto groups = tokens;
        for (auto token : {ge::DT_INT32, ge::DT_INT64}) {
            for (auto group : {ge::DT_INT32, ge::DT_INT64}) {
                data.push_back(ge::DT_BF16);
                weight.push_back(ge::DT_FLOAT);
                phase.push_back(ge::DT_FLOAT);
                tokens.push_back(token);
                groups.push_back(group);
            }
        }
        const std::vector<ge::Format> nd(data.size(), ge::FORMAT_ND);
        const auto configure = [&](OpParamDef &arg, const std::vector<ge::DataType> &types,
                                   bool optional) -> OpParamDef & {
            return arg.ParamType(optional ? OPTIONAL : REQUIRED).DataType(types).Format(nd).UnknownShapeFormat(nd);
        };
        const std::vector<ge::DataType> list(data.size(), ge::DT_INT64);
        configure(this->Input("qkv"), data, false);
        configure(this->Input("head_counts"), list, true).ValueDepend(OPTIONAL);
        configure(this->Input("norm_query_weight"), weight, true);
        configure(this->Input("norm_key_weight"), weight, true);
        configure(this->Input("rope_cos"), phase, false);
        configure(this->Input("rope_sin"), phase, false);
        configure(this->Input("rotary_dim"), list, true).ValueDepend(OPTIONAL);
        configure(this->Input("token_indices"), tokens, true);
        configure(this->Input("weight_indices"), groups, true);
        for (const char *output : {"query", "key", "value"}) {
            configure(this->Output(output), data, false);
        }
        configure(this->Output("k_cache"), data, true);
        this->Attr("norm_type").AttrType(REQUIRED).Int();
        this->Attr("rope_type").AttrType(REQUIRED).Int();
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-5);
        this->Attr("output_bnsd").AttrType(OPTIONAL).Bool(true);
        this->Attr("norm_out_fp32").AttrType(OPTIONAL).Bool(false);
        this->Attr("rope_fused").AttrType(OPTIONAL).Bool(false);
        this->Attr("norm_bf16_gain").AttrType(OPTIONAL).Bool(false);
        this->Attr("k_cache_mode").AttrType(OPTIONAL).Int(0);
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(EagleSplitNormRopeConcatV2);
} // namespace ops

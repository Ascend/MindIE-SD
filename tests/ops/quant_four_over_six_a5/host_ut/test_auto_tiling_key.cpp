/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "platform/platform_infos_def.h"
#include "quant_four_over_six_a5_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "op_infer_shape_context_builder.h"

namespace optiling {
ge::graphStatus Tiling4QuantFourOverSixA5(gert::TilingContext *context);
}

namespace ops {
ge::graphStatus InferShapeForQuantFourOverSixA5(gert::InferShapeContext *context);
}

namespace {
void Check(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Fused/sparse are merged and selected by host tiling from elements = rows * cols:
//   elements <  1,310,720 -> tilingKey 12 (fused)
//   elements >= 1,310,720 -> tilingKey 13 (D4NORM sparse)
void RunCase(int64_t rows, int64_t cols, int64_t expectedTilingKey, const std::string &label) {
    optiling::QuantFourOverSixA5CompileInfo compileInfo = {};
    const gert::StorageShape xShape({rows, cols}, {rows, cols});
    const int64_t scaleLast = ((cols + 31) / 32 + 1) / 2;
    const gert::StorageShape scaleShape({rows, scaleLast, 2}, {rows, scaleLast, 2});

    gert::Tensor x(xShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_BF16, nullptr);
    gert::Tensor y(xShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT4_E2M1, nullptr);
    gert::Tensor mxscale(scaleShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT8_E8M0, nullptr);
    const std::vector<gert::Tensor *> inputs = {&x};
    const std::vector<gert::Tensor *> outputs = {&y, &mxscale};
    auto tilingData = gert::TilingData::CreateCap(16384);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector *>(workspaceHolder.get());
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    auto tilingFaker = gert::TilingContextFaker();
    tilingFaker.IrInstanceNum({1}, {1, 1});
    tilingFaker.InputTensors(inputs).OutputTensors(outputs);
    // The V2 attribute set has no path_mode / impl_mode; the host derives the path itself.
    tilingFaker.Attr("axis", static_cast<int64_t>(-1));
    tilingFaker.Attr("round_mode", ge::AscendString("rint"));
    tilingFaker.Attr("dst_type", static_cast<int64_t>(40));
    tilingFaker.Attr("blocksize", static_cast<int64_t>(32));
    tilingFaker.Attr("scale_alg", static_cast<int64_t>(2));
    tilingFaker.Attr("dst_type_max", 4.0F);
    auto tilingHolder = tilingFaker.SetOpType("QuantFourOverSixA5")
                            .CompileInfo(&compileInfo)
                            .PlatformInfo(reinterpret_cast<char *>(&platformInfo))
                            .TilingData(tilingData.get())
                            .Workspace(workspace)
                            .Build();
    auto tilingContext = tilingHolder.GetContext();
    Check(tilingContext != nullptr, label + ": failed to build tiling context");

    std::map<std::string, std::string> socInfos = {{"cube_core_cnt", "32"}, {"vector_core_cnt", "64"},
        {"core_type_list", "CubeCore,VectorCore"}, {"l2_size", "117440512"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "196608"}, {"l0_a_size", "65536"},
        {"l0_b_size", "65536"}, {"l0_c_size", "65536"}, {"l1_size", "524288"}, {"bt_size", "0"},
        {"load3d_constraints", "1"}, {"cube_freq", "cube_freq"}};
    std::map<std::string, std::string> intrinsics = {
        {"Intrinsic_data_move_l12ub", "float16"}, {"Intrinsic_data_move_l0c2ub", "float16"}};
    auto platformInfoPtr = tilingContext->GetPlatformInfo();
    Check(platformInfoPtr != nullptr, label + ": platform info is null");
    platformInfoPtr->SetPlatformRes("SoCInfo", socInfos);
    platformInfoPtr->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfoPtr->SetCoreNumByCoreType("AICore");
    platformInfoPtr->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<std::string, std::string> versions = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platformInfoPtr->SetPlatformRes("version", versions);

    auto tilingStatus = optiling::Tiling4QuantFourOverSixA5(tilingContext);
    Check(tilingStatus == ge::GRAPH_SUCCESS, label + ": tiling failed");
    const int64_t actualTilingKey = tilingContext->GetTilingKey();
    Check(actualTilingKey == expectedTilingKey,
        label + ": expected tilingKey=" + std::to_string(expectedTilingKey) + ", got " +
            std::to_string(actualTilingKey) + " (elements=" + std::to_string(rows * cols) + ")");

    auto contextBuilder = gert::OpInferShapeContextBuilder();
    contextBuilder.OpType("QuantFourOverSixA5").OpName("QuantFourOverSixA5");
    contextBuilder.IONum(1, 2);
    contextBuilder.OutputTensorDesc(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND);
    contextBuilder.OutputTensorDesc(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND);
    contextBuilder.AppendAttr(static_cast<int64_t>(-1));
    contextBuilder.AppendAttr(ge::AscendString("rint"));
    contextBuilder.AppendAttr(static_cast<int64_t>(40));
    contextBuilder.AppendAttr(static_cast<int64_t>(32));
    contextBuilder.AppendAttr(static_cast<int64_t>(2));
    contextBuilder.AppendAttr(4.0F);
    contextBuilder.InputTensors(inputs);
    auto inferContext = contextBuilder.Build();
    auto status = ops::InferShapeForQuantFourOverSixA5(inferContext.GetContext());
    Check(status == ge::GRAPH_SUCCESS, label + ": infershape failed");
    auto yOut = inferContext.GetContext()->GetOutputShape(0);
    auto scaleOut = inferContext.GetContext()->GetOutputShape(1);
    Check(yOut != nullptr && *yOut == xShape.GetShape(), label + ": unexpected y shape");
    Check(scaleOut != nullptr && *scaleOut == scaleShape.GetShape(), label + ": unexpected mxscale shape");
}
} // namespace

int main() {
    try {
        // 8 x 256 = 2,048 elements -> fused (tilingKey 12).
        RunCase(8, 256, 12, "8x256 fused");
        // 512 x 5120 = 2,621,440 elements -> D4NORM sparse (tilingKey 13).
        RunCase(512, 5120, 13, "512x5120 sparse");
        std::cout << "AUTO_TILING_KEY_PASS" << std::endl;
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << "[FAILED] " << ex.what() << std::endl;
        return 1;
    }
}

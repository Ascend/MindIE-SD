/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All Rights Reserved.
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
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "la_preprocess_tiling.h"

#include <algorithm>
#include <string>
#include <cinttypes>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace std;

namespace optiling {

// Both supported targets use arch 2201 with the default 256 B and 8 KiB Ascend C reservations.
constexpr uint64_t MAX_USABLE_UB_BYTES = 192 * 1024 - 256 - 8 * 1024;

ge::graphStatus LaPreprocessTilingFunc(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *qShape = context->GetInputShape(0);
    const gert::StorageShape *kShape = context->GetInputShape(1);
    const gert::StorageShape *vShape = context->GetInputShape(2);

    if (qShape == nullptr || kShape == nullptr || vShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t batchSize = static_cast<uint32_t>(qShape->GetStorageShape().GetDim(0));
    const uint64_t qSeqLen = qShape->GetStorageShape().GetDim(1);
    const uint64_t kSeqLen = kShape->GetStorageShape().GetDim(1);
    const uint64_t vSeqLen = vShape->GetStorageShape().GetDim(1);
    uint32_t headNum = static_cast<uint32_t>(qShape->GetStorageShape().GetDim(2));
    auto headDim = qShape->GetStorageShape().GetDim(3);
    if (headDim != 128 && headDim != 256) {
        return ge::GRAPH_FAILED;
    }

    if (context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *alignLen = context->GetAttrs()->GetInt(0);
    const auto *keepQkDtype = context->GetAttrs()->GetBool(1);
    if (alignLen == nullptr || *alignLen <= 0 || keepQkDtype == nullptr || context->GetInputDesc(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (headNum > 1) {
        // CopyOut requires (paddedLen - 1) * headDim * 2 bytes to fit in the uint32 DMA stride.
        const uint64_t maxPaddedLen = UINT32_MAX / (headDim * sizeof(uint16_t)) + 1;
        const uint64_t maxSeqLen = maxPaddedLen - maxPaddedLen % *alignLen;
        if (qSeqLen > maxSeqLen || kSeqLen > maxSeqLen || vSeqLen > maxSeqLen) {
            OP_LOGE(context->GetNodeName(), "LaPreprocess output DMA destination stride exceeds uint32 range.");
            return ge::GRAPH_FAILED;
        }
    }
    auto dataType = context->GetInputDesc(0)->GetDataType();

    if ((dataType != ge::DT_BF16 && dataType != ge::DT_FLOAT16) || (*keepQkDtype && dataType != ge::DT_BF16)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        const auto *input = context->GetInputDesc(i);
        const auto *output = context->GetOutputDesc(i);
        const auto outType = *keepQkDtype && i < 2 ? ge::DT_BF16 : ge::DT_FLOAT16;
        if (input == nullptr || output == nullptr || input->GetDataType() != dataType ||
            output->GetDataType() != outType) {
            return ge::GRAPH_FAILED;
        }
    }
    // Keys 0/1 select BF16/FP16 at D=128, and keys 2/3 select the same types at D=256.
    uint32_t tilingKey = (headDim == 256 ? 2U : 0U) + (dataType == ge::DT_FLOAT16 ? 1U : 0U);
    if (*keepQkDtype) {
        tilingKey = headDim == 256 ? 5U : 4U;
    }

    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t reportedUbSize = 0;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, reportedUbSize);
    // The platform may already report a reduced budget. Do not subtract the reservations twice.
    const uint64_t ubSize = std::min(reportedUbSize, MAX_USABLE_UB_BYTES);
    // Reserve one zero-filled head for padding. BF16 also needs an FP32 cast buffer.
    uint64_t padBytes = headDim * sizeof(uint16_t);
    uint64_t bytesPerElement = sizeof(uint16_t) + (dataType == ge::DT_BF16 ? sizeof(float) : 0);
    uint64_t bytesPerToken = static_cast<uint64_t>(headNum) * headDim * bytesPerElement;
    if (headNum == 0 || padBytes + bytesPerToken > ubSize) {
        return ge::GRAPH_FAILED;
    }
    uint32_t aivecNum = platformInfo.GetCoreNumAiv();

    LaPreprocessTilingData tiling;
    tiling.set_batchSize(batchSize);
    tiling.set_qSeqLen(static_cast<uint32_t>(qSeqLen));
    tiling.set_kSeqLen(static_cast<uint32_t>(kSeqLen));
    tiling.set_vSeqLen(static_cast<uint32_t>(vSeqLen));
    tiling.set_headNum(headNum);
    tiling.set_headDim(headDim);
    tiling.set_alignLen(*alignLen);
    tiling.set_ubSize(ubSize);

    context->SetBlockDim(aivecNum);
    context->SetTilingKey(tilingKey);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForLaPreprocess(gert::TilingParseContext *context) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(LaPreprocess)
    .Tiling(LaPreprocessTilingFunc)
    .TilingParse<LaPreprocessCompileInfo>(TilingPrepareForLaPreprocess);

} // namespace optiling

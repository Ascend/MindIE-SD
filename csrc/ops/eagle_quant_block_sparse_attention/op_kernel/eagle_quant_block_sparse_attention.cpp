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

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

#define __ENABLE_ASCENDC_PRINTF__
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "eagle_quant_block_sparse_attention_tilingkey.h"
#include "eagle_quant_block_sparse_attention_kernel_interface.cpp"

extern "C" __global__ __aicore__ void eagle_quant_block_sparse_attention(__gm__ uint8_t *query, __gm__ uint8_t *key,
    __gm__ uint8_t *value, __gm__ uint8_t *blockSparseMask, __gm__ uint8_t *mask, __gm__ uint8_t *blockShape,
    __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKv, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *query_scale, __gm__ uint8_t *key_scale, __gm__ uint8_t *value_scale,
    __gm__ uint8_t *query_level0_scale, __gm__ uint8_t *key_level0_scale, __gm__ uint8_t *value_level0_scale,
    __gm__ uint8_t *learnableSink, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
    __gm__ uint8_t *tiling) {
    if (TILING_KEY_VAR >= RFA_BASE_TILING) {
        __gm__ uint8_t *user = AscendC::GetUserWorkspace(workspace);
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        // 读取tilingKey进行kernel分发
        __gm__ EagleQuantBlockSparseAttentionTilingData *tilingDataPtr =
            reinterpret_cast<__gm__ EagleQuantBlockSparseAttentionTilingData *>(tiling);
        uint64_t tilingKey = tilingDataPtr->tilingKey;

#if (__CCE_AICORE__ == 310)
        TILING_KEY_IS(QKMXFP8_VFP8_QTND_OF16_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QBNSD_OF16_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QTND_OBF16_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QBNSD_OBF16_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_SINK_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_LSE_OUT_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_LSE_OUT_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_LSE_OUT_KEY);
        TILING_KEY_IS(QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_LSE_OUT_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_APPROX_LSE_OUT_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_EXP_LSE_OUT_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_LSE_OUT_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_LSE_OUT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_TND_F16_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_BNSD_F16_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_TND_BF16_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_BNSD_BF16_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_TND_F16_LSE_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_BNSD_F16_LSE_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_TND_BF16_LSE_SPLIT_KEY);
        TILING_KEY_IS(QKINT8_VFP8_BNSD_BF16_LSE_SPLIT_KEY);
        TILING_KEY_IS(QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_APPROX_KEY);
        TILING_KEY_IS(QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_EXP_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_APPROX_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_EXP_KEY);
        TILING_KEY_IS(QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_KEY);
        TILING_KEY_IS(QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_KEY);
        TILING_KEY_IS(QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QTND_OF16_LSE_OUT_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QBNSD_OF16_LSE_OUT_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QTND_OBF16_LSE_OUT_KEY);
        TILING_KEY_IS(QKMXFP8_VFP8_QBNSD_OBF16_LSE_OUT_KEY);
#if TILING_KEY_VAR == QKINT8_VFP8E4M3_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_SINK_KEY
        BsaInferIntfRegular<int8_t, float8_e4m3_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 1, Epilogue::LseMode::SINK, Epilogue::LseFormat::BNS1>(query, key, value,
            mask, blockTable, query_scale, key_scale, value_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv,
            blockSparseMask, user, nullptr, tiling, learnableSink);
#elif TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OF16_KEY || TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OF16_LSE_OUT_KEY
        constexpr auto lseMode = TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OF16_LSE_OUT_KEY ? Epilogue::LseMode::OUT_ONLY
                                                                                      : Epilogue::LseMode::NONE;
        BsaInferIntfRegular<float8_e4m3_t, float8_e4m3_t, half, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 3, lseMode, Epilogue::LseFormat::TN1>(query, key, value, mask, blockTable,
            query_scale, key_scale, value_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask,
            user, softmaxLse, tiling);
#elif TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OF16_KEY || TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OF16_LSE_OUT_KEY
        constexpr auto lseMode = TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OF16_LSE_OUT_KEY ? Epilogue::LseMode::OUT_ONLY
                                                                                       : Epilogue::LseMode::NONE;
        BsaInferIntfRegular<float8_e4m3_t, float8_e4m3_t, half, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 3, lseMode, Epilogue::LseFormat::BNS1>(query, key, value, mask, blockTable,
            query_scale, key_scale, value_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask,
            user, softmaxLse, tiling);
#elif TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OBF16_KEY || TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OBF16_LSE_OUT_KEY
        constexpr auto lseMode = TILING_KEY_VAR == QKMXFP8_VFP8_QTND_OBF16_LSE_OUT_KEY ? Epilogue::LseMode::OUT_ONLY
                                                                                       : Epilogue::LseMode::NONE;
        BsaInferIntfRegular<float8_e4m3_t, float8_e4m3_t, bfloat16_t, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 3, lseMode, Epilogue::LseFormat::TN1>(query, key, value, mask, blockTable,
            query_scale, key_scale, value_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask,
            user, softmaxLse, tiling);
#elif TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OBF16_KEY || TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OBF16_LSE_OUT_KEY
        constexpr auto lseMode = TILING_KEY_VAR == QKMXFP8_VFP8_QBNSD_OBF16_LSE_OUT_KEY ? Epilogue::LseMode::OUT_ONLY
                                                                                        : Epilogue::LseMode::NONE;
        BsaInferIntfRegular<float8_e4m3_t, float8_e4m3_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 3, lseMode, Epilogue::LseFormat::BNS1>(query, key, value, mask, blockTable,
            query_scale, key_scale, value_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask,
            user, softmaxLse, tiling);
#elif TILING_KEY_VAR / 10000000000ULL == 905001ULL
        // Qmode1. Decode the registered INT8 keys at compile time, sharing a single
        // call site across layouts, output types, LSE flags and probability encodings.
        constexpr auto probability = static_cast<Epilogue::QMode1Probability>((TILING_KEY_VAR / 100000ULL) % 10);
        constexpr bool tnd = (TILING_KEY_VAR % 10) == 2;
        constexpr bool bf16 = (TILING_KEY_VAR / 10) % 10000 == 5555;
        constexpr bool saveLse = (TILING_KEY_VAR / 100000000ULL) % 10 == 1;
        constexpr auto layout = tnd ? BsaKernelArch35::Format::TND : BsaKernelArch35::Format::BNSD;
        constexpr auto lseFormat = tnd ? Epilogue::LseFormat::TN1 : Epilogue::LseFormat::BNS1;
        constexpr auto lseMode = saveLse ? Epilogue::LseMode::OUT_ONLY : Epilogue::LseMode::NONE;
        using Output = std::conditional_t<bf16, bfloat16_t, half>;
        BsaInferIntfRegular<int8_t, float8_e4m3_t, Output, half, float, layout, layout, 1, lseMode, lseFormat,
            probability>(query, key, value, mask, blockTable, query_scale, key_scale, value_scale, attentionOut,
            actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, softmaxLse, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_APPROX_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 2>(query, key, value, mask, blockTable, query_scale, key_scale, value_scale,
            query_level0_scale, key_level0_scale, value_level0_scale, attentionOut, actualSeqLengths,
            actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_APPROX_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2>(query, key, value, mask, blockTable, query_scale, key_scale, value_scale,
            query_level0_scale, key_level0_scale, value_level0_scale, attentionOut, actualSeqLengths,
            actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 2>(query, key, value, mask, blockTable, query_scale, key_scale, value_scale,
            query_level0_scale, key_level0_scale, value_level0_scale, attentionOut, actualSeqLengths,
            actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2>(query, key, value, mask, blockTable, query_scale, key_scale, value_scale,
            query_level0_scale, key_level0_scale, value_level0_scale, attentionOut, actualSeqLengths,
            actualSeqLengthsKv, blockSparseMask, user, tiling);

#elif TILING_KEY_VAR == QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_NOMASK_EXP_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 2, NpuArch::Epilogue::QMode2SoftmaxAlgo::EXP>(query, key, value, mask,
            blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale, value_level0_scale,
            attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_EXP_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, NpuArch::Epilogue::QMode2SoftmaxAlgo::EXP>(query, key, value, mask,
            blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale, value_level0_scale,
            attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QTND_KVTND_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::TND,
            BsaKernelArch35::Format::TND, 2, NpuArch::Epilogue::QMode2SoftmaxAlgo::EXP>(query, key, value, mask,
            blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale, value_level0_scale,
            attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, NpuArch::Epilogue::QMode2SoftmaxAlgo::EXP>(query, key, value, mask,
            blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale, value_level0_scale,
            attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_APPROX_LSE_OUT_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, Epilogue::QMode2SoftmaxAlgo::APPROX, Epilogue::LseMode::OUT_ONLY>(query,
            key, value, mask, blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale,
            value_level0_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling,
            softmaxLse);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_NOMASK_EXP_LSE_OUT_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, half, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, Epilogue::QMode2SoftmaxAlgo::EXP, Epilogue::LseMode::OUT_ONLY>(query, key,
            value, mask, blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale,
            value_level0_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling,
            softmaxLse);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_APPROX_LSE_OUT_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, Epilogue::QMode2SoftmaxAlgo::APPROX, Epilogue::LseMode::OUT_ONLY>(query,
            key, value, mask, blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale,
            value_level0_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling,
            softmaxLse);
#elif TILING_KEY_VAR == QKV_MXFP4_QBNSD_KVBNSD_NOCACHE_SMF16_REF32_OBF16_NOMASK_EXP_LSE_OUT_KEY
        BsaInferIntfRegular<fp4x2_e2m1_t, fp4x2_e2m1_t, bfloat16_t, half, float, BsaKernelArch35::Format::BNSD,
            BsaKernelArch35::Format::BNSD, 2, Epilogue::QMode2SoftmaxAlgo::EXP, Epilogue::LseMode::OUT_ONLY>(query, key,
            value, mask, blockTable, query_scale, key_scale, value_scale, query_level0_scale, key_level0_scale,
            value_level0_scale, attentionOut, actualSeqLengths, actualSeqLengthsKv, blockSparseMask, user, tiling,
            softmaxLse);
#endif
#endif
    }
}

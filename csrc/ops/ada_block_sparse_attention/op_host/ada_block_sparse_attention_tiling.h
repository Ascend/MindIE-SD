/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ADA_BLOCK_SPARSE_ATTENTION_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ADA_BLOCK_SPARSE_ATTENTION_H_
#include <cstdint>
#include <vector>
#include <queue>
#include <string>
#include "exe_graph/runtime/tiling_context.h"

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "register/op_def_registry.h"
#ifdef ASCENDC_OP_TEST
#define AdaBSA_EXTERN_C extern "C"
#else
#define AdaBSA_EXTERN_C
#endif

#include "ada_block_sparse_attention_compile_info.h"
#include "ada_block_sparse_attention_tiling_const.h"
#include "ada_block_sparse_attention_tiling_context.h"
#include "ada_block_sparse_attention_tiling_struct.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AdaBSABaseParams)
TILING_DATA_FIELD_DEF(uint8_t, causal); // bool(uint8)
TILING_DATA_FIELD_DEF(uint32_t, sparseSize);
TILING_DATA_FIELD_DEF(uint32_t, sparseMaskS1);
TILING_DATA_FIELD_DEF(uint32_t, sparseMaskS2);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, headNumSize);
TILING_DATA_FIELD_DEF(uint32_t, seqSize);
TILING_DATA_FIELD_DEF(uint32_t, headSize);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(int32_t, preTokens);
TILING_DATA_FIELD_DEF(int32_t, nextTokens);
TILING_DATA_FIELD_DEF(uint32_t, dimNumOfseq);
TILING_DATA_FIELD_DEF(uint32_t, typeByteNum);
TILING_DATA_FIELD_DEF(uint32_t, seqInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, softmaxOuterSize);
TILING_DATA_FIELD_DEF(uint32_t, prefixSeqInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, usePseShift);
TILING_DATA_FIELD_DEF(uint32_t, useMask);
TILING_DATA_FIELD_DEF(uint32_t, headNumRatio);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskElemType);
TILING_DATA_FIELD_DEF(uint32_t, maskTypeByteNum);
TILING_DATA_FIELD_DEF(uint32_t, outputTypeByteNum);
TILING_DATA_FIELD_DEF(uint32_t, softmaxTypeByteNum);
TILING_DATA_FIELD_DEF(uint32_t, sparseMode);
TILING_DATA_FIELD_DEF(uint32_t, alignedHeadSize);
TILING_DATA_FIELD_DEF(uint32_t, layoutType);
TILING_DATA_FIELD_DEF(uint32_t, maskKVsSize);
TILING_DATA_FIELD_DEF(uint32_t, maskQsSize);
TILING_DATA_FIELD_DEF(uint32_t, isLayoutSH);
TILING_DATA_FIELD_DEF(uint32_t, isActualSeqLengthsNull);
TILING_DATA_FIELD_DEF(uint32_t, isActualSeqLengthsKVNull);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsSize);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsKVSize);
TILING_DATA_FIELD_DEF(uint32_t, isKvContinuous);
TILING_DATA_FIELD_DEF(uint32_t, fromFused);
TILING_DATA_FIELD_DEF(uint32_t, isBSNDOut);
TILING_DATA_FIELD_DEF(uint32_t, isIFA);
TILING_DATA_FIELD_DEF(uint32_t, isSoftMaxLseEnable);
TILING_DATA_FIELD_DEF(uint32_t, isActualSharedPrefixLenNull);
TILING_DATA_FIELD_DEF(uint32_t, isQHasLeftPadding);
TILING_DATA_FIELD_DEF(uint32_t, isKVHasLeftPadding);
TILING_DATA_FIELD_DEF(uint32_t, qkHeadSize);
TILING_DATA_FIELD_DEF(uint32_t, vHeadSize);
TILING_DATA_FIELD_DEF(uint32_t, gOfMla);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSABaseParamsOp, AdaBSABaseParams)

BEGIN_TILING_DATA_DEF(AdaBSABaseApiBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, headNumSize);
TILING_DATA_FIELD_DEF(uint32_t, headSize);
TILING_DATA_FIELD_DEF(uint32_t, maskTypeByteNum);

TILING_DATA_FIELD_DEF(uint32_t, inputLayoutType);
TILING_DATA_FIELD_DEF(uint32_t, kvHeadNumSize);
TILING_DATA_FIELD_DEF(uint32_t, maxSeqLen);
TILING_DATA_FIELD_DEF(uint32_t, maxKvSeqLen);
TILING_DATA_FIELD_DEF(uint32_t, totalQBlkNum);
TILING_DATA_FIELD_DEF(uint32_t, embeddingSizeV);
TILING_DATA_FIELD_DEF(uint32_t, quantType);
TILING_DATA_FIELD_DEF(uint32_t, dataShapeType);
TILING_DATA_FIELD_DEF(uint32_t, scaleType);
TILING_DATA_FIELD_DEF(uint64_t, workSize);
TILING_DATA_FIELD_DEF(float, tor);
TILING_DATA_FIELD_DEF(uint32_t, headStride);
TILING_DATA_FIELD_DEF(uint32_t, maskStride);
TILING_DATA_FIELD_DEF(uint32_t, isTriuMask);
TILING_DATA_FIELD_DEF(uint32_t, isClamp);
TILING_DATA_FIELD_DEF(uint32_t, clampMin);
TILING_DATA_FIELD_DEF(uint32_t, clampMax);
TILING_DATA_FIELD_DEF(uint32_t, tilingHeadSize);
TILING_DATA_FIELD_DEF(uint32_t, tilingParaSize);
TILING_DATA_FIELD_DEF(uint32_t, isLongSeq);
TILING_DATA_FIELD_DEF(uint32_t, isAlibiMaskSqrt);
TILING_DATA_FIELD_DEF(uint32_t, maskType);
TILING_DATA_FIELD_DEF(uint32_t, alibiCompressOffset);
TILING_DATA_FIELD_DEF(uint32_t, alibiLeftAlign);
TILING_DATA_FIELD_DEF(uint32_t, ppMScalar);
TILING_DATA_FIELD_DEF(uint32_t, ppNScalar);
TILING_DATA_FIELD_DEF(uint32_t, totalQBlkNumFirst);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSABaseApiBaseParamsOp, AdaBSABaseApiBaseParams)

BEGIN_TILING_DATA_DEF(AdaBSASeqParams)
// Temporary reuse
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, CoreHeadNumTail); // coreNStart
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, actualS1); // coreNEnd
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, actualCoreNums); // coreSidStart
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, singleCoreHeadNumSize); // coreSidEnd
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, coreSeqPosStart);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, coreSeqPosEnd);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSASeqParamsOp, AdaBSASeqParams)

BEGIN_TILING_DATA_DEF(AdaBSASplitCoreParams)
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, startBlkArray);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, endBlkArray);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSASplitCoreParamsOp, AdaBSASplitCoreParams);

BEGIN_TILING_DATA_DEF(AdaBSASingleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, singleProcessSInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, singleProcessSOuterSize);
TILING_DATA_FIELD_DEF(uint32_t, multiSmaxsInnerLoopTimes);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSASingleCoreParamsOp, AdaBSASingleCoreParams)

BEGIN_TILING_DATA_DEF(AdaBSASingleCoreTensorSize)
TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, maskSize);
TILING_DATA_FIELD_DEF(uint32_t, softmaxMaxSize);
TILING_DATA_FIELD_DEF(uint32_t, softmaxSumSize);
TILING_DATA_FIELD_DEF(uint32_t, softmaxExpSize);
TILING_DATA_FIELD_DEF(uint32_t, softmaxValueSize);
TILING_DATA_FIELD_DEF(uint32_t, spmTmpSize);
TILING_DATA_FIELD_DEF(uint32_t, scmTmpSize);
TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, tmpMMResBmm2PreUbSize);
TILING_DATA_FIELD_DEF(uint32_t, tmpSoftmaxBmm2UbSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSASingleCoreTensorSizeOp, AdaBSASingleCoreTensorSize)

BEGIN_TILING_DATA_DEF(AdaBSAInitOutputParams)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize);
TILING_DATA_FIELD_DEF(int64_t, totalOutputSize);
TILING_DATA_FIELD_DEF(int64_t, totalSoftMaxLseOutputSize);
TILING_DATA_FIELD_DEF(uint32_t, needInit);
TILING_DATA_FIELD_DEF(uint32_t, isOneN);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSAInitOutputParamsOp, AdaBSAInitOutputParams)

BEGIN_TILING_DATA_DEF(AdaBSATilingData)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm1TilingDataRect);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm2TilingDataRect);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm3TilingDataRect);

TILING_DATA_FIELD_DEF_STRUCT(AdaBSABaseParams, adaBSABaseParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSASingleCoreParams, adaBSASingleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSASingleCoreTensorSize, adaBSATensorSizeRect);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSAInitOutputParams, adaBSAInitOutputParams);

TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxFlashTilingDataRect);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBlockSparseAttention, AdaBSATilingData)

BEGIN_TILING_DATA_DEF(AdaBSAInputParams)
TILING_DATA_FIELD_DEF(int64_t, bSize);
TILING_DATA_FIELD_DEF(int64_t, n2Size);
TILING_DATA_FIELD_DEF(int64_t, gSize);
TILING_DATA_FIELD_DEF(int64_t, s1Size);
TILING_DATA_FIELD_DEF(int64_t, s2Size);
TILING_DATA_FIELD_DEF(int64_t, alignedS2);
TILING_DATA_FIELD_DEF(int64_t, dSize);
TILING_DATA_FIELD_DEF(int64_t, valueDSize);
TILING_DATA_FIELD_DEF(float, keepProb);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(int64_t, preTokens);
TILING_DATA_FIELD_DEF(int64_t, nextTokens);
// in pse encoding scenes, s1 and s2 might not equal with s1, s2 in Q, K
TILING_DATA_FIELD_DEF(int64_t, pseS1Size);
TILING_DATA_FIELD_DEF(int64_t, pseS2Size);
TILING_DATA_FIELD_DEF(uint32_t, pseBSize);
TILING_DATA_FIELD_DEF(uint32_t, bandIndex);

// 1: BSH/BSND, 2: SBH, 3: BNSD
TILING_DATA_FIELD_DEF(uint8_t, layoutType);
// 0: (B,N2,G,S1,S2), 1: (B,N2,G,1,S2)
TILING_DATA_FIELD_DEF(uint8_t, pseShapeType);
// 0: (B,N2,G,S1,S2), 1: (B,1,1,S1,S2), 2: (1,1,1,S1,S2)
TILING_DATA_FIELD_DEF(uint8_t, attenMaskShapeType);
// 0: fp16, 1: bool(uint8)
TILING_DATA_FIELD_DEF(uint8_t, attenMaskDataType);
// ALL: 0, NONE: 1, ANY: 2, CAUSAL: 3, BAND: 4 };
TILING_DATA_FIELD_DEF(uint8_t, attenMaskCompressMode);
// 0: high precise, 1: high performance, 2: invalid line high precise
TILING_DATA_FIELD_DEF(uint8_t, implMode);
TILING_DATA_FIELD_DEF(uint8_t, sparseType);
TILING_DATA_FIELD_DEF(uint8_t, fromFused);
TILING_DATA_FIELD_DEF(uint8_t, pseEncodeType);
TILING_DATA_FIELD_DEF(uint8_t, isSoftMaxLseEnable);
TILING_DATA_FIELD_DEF(uint16_t, remain);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS2Size);
TILING_DATA_FIELD_DEF(uint32_t, pseType);
TILING_DATA_FIELD_DEF(uint32_t, rsv1);
TILING_DATA_FIELD_DEF(int64_t, qStartIdx);
TILING_DATA_FIELD_DEF(int64_t, kvStartIdx);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSAInputParamsOp, AdaBSAInputParams)

BEGIN_TILING_DATA_DEF(AdaBSAMultiCoreParams)
TILING_DATA_FIELD_DEF(int32_t, coreNum);
TILING_DATA_FIELD_DEF(int32_t, reserve);
// BN2GS1.o
TILING_DATA_FIELD_DEF(int64_t, totalSize);
// BN2GS1.o / core_num
TILING_DATA_FIELD_DEF(int64_t, splitFactorSize);
TILING_DATA_FIELD_DEF(int64_t, splitFactorTailSize);
TILING_DATA_FIELD_DEF_ARR(int64_t, 48, sparseStartIdx);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSAMultiCoreParamsOp, AdaBSAMultiCoreParams)

BEGIN_TILING_DATA_DEF(AdaBSACoreParams)
TILING_DATA_FIELD_DEF(int32_t, s1BaseSize);
TILING_DATA_FIELD_DEF(int32_t, s1BaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, s1OuterSize);
TILING_DATA_FIELD_DEF(int32_t, s1Vec2BaseSize);
TILING_DATA_FIELD_DEF(int32_t, s1Vec2BaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, s1Vec2OuterSize);
TILING_DATA_FIELD_DEF(int32_t, s2BaseSize);
TILING_DATA_FIELD_DEF(int32_t, s2BaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, s2OuterSize);
TILING_DATA_FIELD_DEF(int32_t, dBaseSize);
TILING_DATA_FIELD_DEF(int32_t, dBaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, dOuterSize);
TILING_DATA_FIELD_DEF(int32_t, bBaseSize);
TILING_DATA_FIELD_DEF(int32_t, bBaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, bOuterSize);
TILING_DATA_FIELD_DEF(int32_t, n2BaseSize);
TILING_DATA_FIELD_DEF(int32_t, n2BaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, n2OuterSize);
TILING_DATA_FIELD_DEF(int32_t, gBaseSize);
TILING_DATA_FIELD_DEF(int32_t, gBaseTailSize);
TILING_DATA_FIELD_DEF(int64_t, gOuterSize);
TILING_DATA_FIELD_DEF(int32_t, nRatio);
TILING_DATA_FIELD_DEF(int32_t, rsvd);
TILING_DATA_FIELD_DEF(int64_t, s1SparseValidSize);
TILING_DATA_FIELD_DEF(int64_t, s2SparseValidSize);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS1);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS2);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSACoreParamsOp, AdaBSACoreParams)

BEGIN_TILING_DATA_DEF(AdaBSATensorSizeParams)
TILING_DATA_FIELD_DEF(int32_t, bmm1ResUbSize);
TILING_DATA_FIELD_DEF(int32_t, attenMaskUbSize);
TILING_DATA_FIELD_DEF(int32_t, pseUbSize);
TILING_DATA_FIELD_DEF(int32_t, dropMaskUbSize);
TILING_DATA_FIELD_DEF(int32_t, castUbSize);
TILING_DATA_FIELD_DEF(int32_t, softmaxMaxUbSize);
TILING_DATA_FIELD_DEF(int32_t, softmaxSumUbSize);
TILING_DATA_FIELD_DEF(int32_t, softmaxExpUbSize);
TILING_DATA_FIELD_DEF(int32_t, apiTmpBufferBytes);
TILING_DATA_FIELD_DEF(int32_t, bmm2ResUbSize);
TILING_DATA_FIELD_DEF(int32_t, inputQueBytes);
TILING_DATA_FIELD_DEF(int32_t, outputQueBytes);
// API buffer use remain space of ub
TILING_DATA_FIELD_DEF(int32_t, tmpBufBytes);
TILING_DATA_FIELD_DEF(int32_t, softmaxMaxOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, softmaxSumOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, maxSumApiOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, customSoftmaxApiOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, pseTbufOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, dropoutApiOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, maxSumApiSize);
TILING_DATA_FIELD_DEF(int32_t, customSoftmaxApiSize);
TILING_DATA_FIELD_DEF(int32_t, dropoutApiSize);
TILING_DATA_FIELD_DEF(int32_t, attenMaskApiSize);
TILING_DATA_FIELD_DEF(int32_t, attenMaskApiOffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, bmm1ProcessTInStage2Size);
TILING_DATA_FIELD_DEF(int32_t, bmm1ProcessTInStage2OffsetBytes);
// workspace
TILING_DATA_FIELD_DEF(int32_t, wkspSection1OffsetBytes);
TILING_DATA_FIELD_DEF(int32_t, wkspSection2OffsetBytes);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSATensorSizeParamsOp, AdaBSATensorSizeParams)

BEGIN_TILING_DATA_DEF(AdaBSAMLAGeneralTilingData)
TILING_DATA_FIELD_DEF_STRUCT(AdaBSAInputParams, AdaBSAinputParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSAMultiCoreParams, AdaBSAmultiCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSACoreParams, AdaBSAcoreParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSATensorSizeParams, AdaBSAtensorSizeParams);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm1TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm2TilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxFlashTilingData);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000000000, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000000001, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000000002, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000000003, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000100000, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000100001, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000100002, AdaBSAMLAGeneralTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_4000000000000100003, AdaBSAMLAGeneralTilingData)

BEGIN_TILING_DATA_DEF(AdaBSABaseApiTilingData)
TILING_DATA_FIELD_DEF_STRUCT(AdaBSABaseApiBaseParams, adaBSABaseApiBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSASplitCoreParams, adaBSASplitCoreParams);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBSA_1000000000000112288, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_1000000000000122288, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000002004000012, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000000004001012, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000010004001012, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000000004000012, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000010004000012, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000002004010112, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000000004010112, AdaBSABaseApiTilingData)
REGISTER_TILING_DATA_CLASS(AdaBSA_2000000010004010112, AdaBSABaseApiTilingData)

BEGIN_TILING_DATA_DEF(AdaBSAInputParamsRegbase)
TILING_DATA_FIELD_DEF(int64_t, bSize);
TILING_DATA_FIELD_DEF(int64_t, n2Size);
TILING_DATA_FIELD_DEF(int64_t, gSize);
TILING_DATA_FIELD_DEF(int64_t, s1Size);
TILING_DATA_FIELD_DEF(int64_t, s2Size);
TILING_DATA_FIELD_DEF(int64_t, alignedS2);
TILING_DATA_FIELD_DEF(int64_t, dSize);
TILING_DATA_FIELD_DEF(int64_t, dSizeV);
TILING_DATA_FIELD_DEF(float, keepProb);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(int64_t, preTokens);
TILING_DATA_FIELD_DEF(int64_t, nextTokens);
// in pse encoding scenes, s1 and s2 might not equal with s1, s2 in Q, K
TILING_DATA_FIELD_DEF(int64_t, pseS1Size);
TILING_DATA_FIELD_DEF(int64_t, pseS2Size);
TILING_DATA_FIELD_DEF(uint32_t, pseBSize);
TILING_DATA_FIELD_DEF(uint32_t, bandIndex);

// 1: BSH/BSND, 2: SBH, 3: BNSD
TILING_DATA_FIELD_DEF(uint8_t, layoutType);
// 0: (B,N2,G,S1,S2), 1: (B,N2,G,1,S2)
TILING_DATA_FIELD_DEF(uint8_t, pseShapeType);
// 0: (B,N2,G,S1,S2), 1: (B,1,1,S1,S2), 2: (1,1,1,S1,S2)
TILING_DATA_FIELD_DEF(uint8_t, attenMaskShapeType);
// 0: fp16, 1: bool(uint8)
TILING_DATA_FIELD_DEF(uint8_t, attenMaskDataType);
// ALL: 0, NONE: 1, ANY: 2, CAUSAL: 3, BAND: 4 };
TILING_DATA_FIELD_DEF(uint8_t, attenMaskCompressMode);
// 0: high precise, 1: high performance, 2: invalid line high precise
TILING_DATA_FIELD_DEF(uint8_t, implMode);
TILING_DATA_FIELD_DEF(uint8_t, sparseType);
TILING_DATA_FIELD_DEF(uint8_t, needDropMaskOp);
TILING_DATA_FIELD_DEF(uint8_t, dropMaskOuter);
TILING_DATA_FIELD_DEF(uint8_t, pseEncodeType);
TILING_DATA_FIELD_DEF(uint16_t, remain);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS2Size);
TILING_DATA_FIELD_DEF(uint32_t, pseType);
TILING_DATA_FIELD_DEF(uint32_t, rsv1);
TILING_DATA_FIELD_DEF(int64_t, qStartIdx);
TILING_DATA_FIELD_DEF(int64_t, kvStartIdx);
TILING_DATA_FIELD_DEF(int64_t, s1SparseValidSize);
TILING_DATA_FIELD_DEF(int64_t, s2SparseValidSize);
TILING_DATA_FIELD_DEF(int64_t, seed);
TILING_DATA_FIELD_DEF(int64_t, offset);
TILING_DATA_FIELD_DEF(int64_t, keepProbUint8);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS1);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS2);

// AdaBSA
TILING_DATA_FIELD_DEF(uint8_t, deqScaleFlag);
TILING_DATA_FIELD_DEF(uint8_t, deqScale2Flag);
TILING_DATA_FIELD_DEF(uint8_t, isActualSeqLengthsNull);
TILING_DATA_FIELD_DEF(uint8_t, isActualSeqLengthsKVNull);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsSize);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsKVSize);
TILING_DATA_FIELD_DEF(uint8_t, isKvContinuous);
TILING_DATA_FIELD_DEF(uint8_t, fromFused);
TILING_DATA_FIELD_DEF(uint8_t, isBSNDOut);
TILING_DATA_FIELD_DEF(uint8_t, isGqa);
TILING_DATA_FIELD_DEF(uint8_t, isSoftMaxLseEnable);
TILING_DATA_FIELD_DEF(uint8_t, isActualSharedPrefixLenNull);
TILING_DATA_FIELD_DEF(uint8_t, isQHasLeftPadding);
TILING_DATA_FIELD_DEF(uint8_t, isKVHasLeftPadding);
TILING_DATA_FIELD_DEF(uint32_t, ropeHeadSize);
TILING_DATA_FIELD_DEF(uint32_t, prefixSeqInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, headNumRatio);
TILING_DATA_FIELD_DEF(int32_t, blockSize);
TILING_DATA_FIELD_DEF(int32_t, blockTableDim2);
TILING_DATA_FIELD_DEF(int32_t, paBlockNumSum);
TILING_DATA_FIELD_DEF(uint32_t, paLayoutType);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS1Size);
TILING_DATA_FIELD_DEF(uint32_t, isRowInvalid);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBlockSparseInputParamsRegbaseOp, AdaBSAInputParamsRegbase)

BEGIN_TILING_DATA_DEF(AdaBSAMultiCoreParamsRegbase)
TILING_DATA_FIELD_DEF(int32_t, coreNum);
TILING_DATA_FIELD_DEF(int64_t, totalSize);
TILING_DATA_FIELD_DEF(int64_t, s1OuterSize);
TILING_DATA_FIELD_DEF(int64_t, splitFactorSize);
TILING_DATA_FIELD_DEF(int64_t, splitFactorTailSize);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 48, bnStartIdx);
TILING_DATA_FIELD_DEF_ARR(int64_t, 48, sparseStartIdx);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBlockSparseMultiCoreParamsRegbaseOp, AdaBSAMultiCoreParamsRegbase)

BEGIN_TILING_DATA_DEF(AdaBSADropmaskParamsRegbase)
TILING_DATA_FIELD_DEF(int32_t, multiCoreFactorSize);
TILING_DATA_FIELD_DEF(int32_t, baseUbCalSize);
TILING_DATA_FIELD_DEF(int64_t, multiCoreTotalSize);
TILING_DATA_FIELD_DEF(int64_t, shapeTotalSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBlockSparseDropmaskParamsRegbaseOp, AdaBSADropmaskParamsRegbase)

BEGIN_TILING_DATA_DEF(AdaBlockSparseRegbaseInitOutputParams)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize);
TILING_DATA_FIELD_DEF(uint8_t, needInit);
TILING_DATA_FIELD_DEF(uint8_t, isOneN);
TILING_DATA_FIELD_DEF_ARR(uint8_t, 2, rsvd);
TILING_DATA_FIELD_DEF(int64_t, totalOutputSize);
TILING_DATA_FIELD_DEF(int64_t, totalSoftMaxLseOutputSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AdaBlockSparseRegbaseInitOutputParamsOp, AdaBlockSparseRegbaseInitOutputParams)

BEGIN_TILING_DATA_DEF(AdaBSASimplifiedTilingData)
TILING_DATA_FIELD_DEF_STRUCT(AdaBSAInputParamsRegbase, inputParamsRegbase);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSAMultiCoreParamsRegbase, multiCoreParamsRegbase);
TILING_DATA_FIELD_DEF_STRUCT(AdaBSADropmaskParamsRegbase, dropmaskParamsRegbase);
TILING_DATA_FIELD_DEF_STRUCT(AdaBlockSparseRegbaseInitOutputParams, initOutputParams);
END_TILING_DATA_DEF;

class BufferNum {
  public:
    // sum and max always use fp32, shape is (S1, 1), inner axis align 32B.
    size_t bufferS1S2Num; // unit: input dtype
    size_t bufferS1DNum;
    size_t bufferExpNum; // unit: input dtype, shape: [S1, 1], inner axis align 32B.
};

class AdaBSATiling {
  public:
    AdaBSATiling(fe::PlatFormInfos *platFormInfo) : ascendcPlatform(platFormInfo) {}
    ge::graphStatus RunBigKernelTilingWithParams(ContextParamsForAdaBSATiling &contextKeyParams, uint64_t &tilingKey,
        uint32_t &blockDimToBeSet, AdaBSATilingData &tilingData);
    ge::graphStatus AdaBlockSparseAttentionSetTilingData(gert::TilingContext *context, AdaBSATilingData &tilingData);
    bool CheckNonEmptyShapeExceptions(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *shape, const std::string &sName);
    bool fromAdaBSA_ = true;
    bool CheckBaseApiNonEmptyShapeExceptions(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *shape, const std::string &sName);

  protected:
    ge::graphStatus ConvertContextToAdaBSAParams(
        gert::TilingContext *context, ContextParamsForAdaBSATiling &contextKeyParams, AdaBSATilingData &tilingData);
    ge::graphStatus TilingGetTilingKeyAttentionAscendC(uint64_t &tilingKey,
        ContextParamsForAdaBSATiling &contextKeyParams, bool useNewTiling, AdaBSATilingData &tilingData);
    void AdaBSASplitNS(ContextParamsForAdaBSATiling &contextKeyParams, AdaBSATilingData &tilingData,
        uint32_t curCoreNum, std::vector<int64_t> &actualSeqLengths);
    void AdaBSASplitNSTable(ContextParamsForAdaBSATiling &contextKeyParams, AdaBSATilingData &tilingData,
        uint32_t curCoreNum, std::vector<int64_t> &actualSeqLengths, std::vector<int64_t> &actualSeqLengthsKV,
        int64_t actualSharedPrefixLen, bool useBalanceTiling);

    void GetPreNextTokensLeftUp(AdaBSATilingData &tilingData, uint32_t actualSeqLength, uint32_t actualSeqLengthKV,
        int64_t &preTokensLeftUp, int64_t &nextTokensLeftUp);
    void SetSplitCoreMode(AdaBSATilingData &tilingData, uint32_t sOuterFactor);
    void AdaBSASplitSeqOneN(AdaBSATilingData &tilingData, uint32_t curCoreNum, bool isVectorCore);
    bool EnableMTE2BmmPipe(AdaBSATilingData &tilingData, matmul_tiling::MatmulApiTiling &bmm,
        TCubeTiling &bmmTilingData, uint32_t sOuterFactor, uint32_t sInnerFactor);
    void EnableBmmDoubleBuffer(TCubeTiling &bmmTilingData);
    void AdaBSA310PSetBmm1(matmul_tiling::MatmulApiTiling &bmm1);
    void AdaBSA310PSetBmm2(matmul_tiling::MatmulApiTiling &bmm2);
    bool AdaBSACheckBmm1(AdaBSATilingData &tilingData, TCubeTiling &bmm1TilingData, int64_t l1SizeRemain,
        int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor, bool allGM = false, bool autoBaseMNK = false);
    bool SparsePFACheckBmm3(AdaBSATilingData &tilingData, TCubeTiling &bmm3TilingData, int64_t l1SizeRemain,
        int64_t l0CSize, uint32_t sOuterFactor);
    bool AdaBSACheckBmm2(AdaBSATilingData &tilingData, TCubeTiling &bmm1TilingData, int64_t l1SizeRemain,
        int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor, uint32_t dSplitFactor, bool allGM = false,
        bool autoBaseMNK = false);
    void AdaBSASetTensorSize(AdaBSATilingData &tilingData, AdaBSASingleCoreTensorSize &tensorSize,
        uint32_t sOuterFactor, uint32_t sInnerFactor);
    bool AdaBSACheckArgsLegal(AdaBSATilingData &tilingData, int64_t ubSize, int64_t l1Size, int64_t l0CSize,
        uint32_t typeByteSize, uint32_t &sOuterFactor, uint32_t sInnerFactor, bool &updateDiv, uint32_t maskTypeSize,
        uint32_t dSplitFactor);
    ge::graphStatus AdjustBasicBlock(AdaBSATilingData &tilingData, uint32_t &sOuterFactor);
    ge::graphStatus AdaBSAApiTiling(AdaBSATilingData &tilingData, uint32_t typeSize, uint32_t sOuterFactor,
        uint32_t softmaxSInnerFactor, uint32_t softmaxSOuterFactor);
    ge::graphStatus GetRectangleFactor(uint32_t seqSplit, std::queue<uint32_t> &sQueue, int32_t threshold = 16);
    ge::graphStatus SetInputLayout(const char *layout);
    bool GetApiTmpSize(const uint32_t sOuterFactor, const uint32_t sInnerFactor, const uint32_t typeByteSize);
    uint32_t CalculateL1SizeUsed(AdaBSATilingData &tilingData, const uint32_t typeByteSize);
    bool CheckInputDimAndHeadNum(ContextParamsForAdaBSATiling &contextKeyParams, uint32_t nQAttr, uint32_t nKVAttr);
    bool SetTilingHeadNumRatio(ContextParamsForAdaBSATiling &contextKeyParams, const int32_t *numQueryHeads,
        const int32_t *numKeyValueHeads, AdaBSATilingData &tilingData);
    void AdaBlockSparseAttentionInitOutputSplit(uint64_t totalSize, AdaBSATilingData &tilingData, uint32_t curCoreNum);
    void AdaBSAInitSoftmaxLseOutputSplit(uint64_t totalSize, AdaBSATilingData &tilingData);
    void Align(uint32_t &num);
    ge::graphStatus GetBasicShape(uint32_t &b, uint32_t &s, uint32_t &h, uint32_t &seqInnerSize,
        const gert::StorageShape *queryShape, const gert::StorageShape *keyShape, const uint32_t n);
    ge::graphStatus GetBasicShape310P(uint32_t &b, uint32_t &bKV, uint32_t &s, uint32_t &h, uint32_t &seqInnerSize,
        const gert::StorageShape *queryShape, const gert::StorageShape *keyShape, const uint32_t n,
        size_t actualLenDims, size_t actualLenDimsKV);
    ge::graphStatus GetBasicShape910B(uint32_t &b, uint32_t &s, uint32_t &h, uint32_t &seqInnerSize,
        const gert::StorageShape *queryShape, const gert::StorageShape *keyShape, const uint32_t n);
    size_t GetAdaBSAWorkSpaceSize(AdaBSATilingData &tilingData);
    void GetMatMulType(matmul_tiling::DataType &mmInputType, matmul_tiling::DataType &mmOutputType);
    ge::graphStatus CheckKeyValueParamsConsistency(const ContextParamsForAdaBSATiling &contextKeyParams);
    bool CheckActualSeqLength(ContextParamsForAdaBSATiling &contextKeyParams, uint32_t b, uint32_t sQ, uint32_t sKV,
        const gert::Tensor *actualSeqLenQ, const gert::Tensor *actualSeqLenKV, InputLayout inLayout,
        AdaBSATilingData &tilingData);
    bool CheckPseShiftTypeAndShape(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *pseShiftShape, uint32_t b, uint32_t n, uint32_t s1, uint32_t s2);
    bool CheckPATypeAndShape(ContextParamsForAdaBSATiling &contextKeyParams, const gert::Tensor *actualSeqLenKV,
        int32_t b, int32_t n, int32_t h, int32_t headNumRatio);
    bool CheckAttenMaskShape(ContextParamsForAdaBSATiling &contextKeyParams, const int32_t *sparseMode,
        const gert::StorageShape *attenMaskShape, uint32_t sQ, uint32_t sK, uint32_t batchSize);
    bool CheckAntiquantParamsShape(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *antiquantScaleShape, const gert::StorageShape *antiquantOffsetShape, const uint32_t n,
        const uint32_t d, const uint32_t h, AdaBSATilingData &tilingData);
    ge::graphStatus CheckPostQuantParams(
        const ContextParamsForAdaBSATiling &contextKeyParams, uint32_t h, uint32_t n) const;
    ge::graphStatus AdaBSACVDiffSetTensorSize(AdaBSATilingData &tilingData, AdaBSASingleCoreTensorSize &tensorSize,
        uint32_t sOuterFactor, uint32_t sInnerFactor, uint32_t softmaxSOuterFactor);
    bool AdaBSAComputeCVDiffParams(AdaBSATilingData &tilingData, int64_t ubSize, int64_t l1Size, int64_t l0CSize,
        uint32_t typeByteSize, uint32_t &sOuterFactor, uint32_t &sInnerFactor, uint32_t maskTypeSize,
        uint32_t &softmaxSOuterFactor);
    bool FindOptimalTilingBasicBLock(AdaBSATilingData &tilingData, uint32_t &sOuterFactor, uint32_t &sInnerFactor,
        uint32_t &softmaxSOuterFactor, int64_t ubSize, uint32_t typeByteSize, uint32_t maskTypeSize);
    bool FindOptimalTilingSouter(AdaBSATilingData &tilingData, uint32_t &sOuterFactor, uint32_t &sInnerFactor,
        uint32_t &softmaxSOuterFactor, int64_t ubSize, uint32_t typeByteSize, uint32_t maskTypeSize);
    void InferTilingMod(const ContextParamsForAdaBSATiling &contextKeyParams,
        const std::vector<int64_t> &actualSeqLengths, const std::vector<int64_t> &actualSeqLengthsKV,
        uint32_t actualSeqArrayLen, uint32_t hDivN, uint32_t seqInnerSize, int32_t sparseModeVal);
    ge::graphStatus AdjustCVTiling(uint32_t hDivN, uint32_t n, int64_t middle_actualSeqLengths, int64_t ubSize,
        int64_t l1Size, int64_t l0CSize, uint32_t maskElemSize, uint32_t &sOuterFactor, uint32_t &sInnerFactor,
        AdaBSATilingData &tilingData);
    ge::graphStatus AdjustCVTilingCVDiff(int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t maskElemSize,
        uint32_t &sOuterFactor, uint32_t &sInnerFactor, uint32_t &softmaxSOuterFactor, AdaBSATilingData &tilingData);
    bool CheckSparseModeRightDown(ContextParamsForAdaBSATiling &contextKeyParams,
        const std::vector<int64_t> &actualSeqLengths, const std::vector<int64_t> &actualSeqLengthsKV, size_t lenDims);
    ge::graphStatus GetAndCheckEmptyQueryShape(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *queryShape) const;
    void UpdateTilingKeyFlag(ContextParamsForAdaBSATiling &contextKeyParams, uint64_t &tilingKey);
    int64_t AdaBSASetMsdUbSize(
        AdaBSATilingData &tilingData, AdaBSASingleCoreTensorSize &tensorSize, int32_t sInnerFactorTmp) const;
    ge::graphStatus CheckIOType(
        ContextParamsForAdaBSATiling &contextKeyParams, AdaBSATilingData &tilingData, int32_t &outputDataTypeSize);
    ge::graphStatus CheckD(ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckDimNums(ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckMaskType(
        ContextParamsForAdaBSATiling &contextKeyParams, AdaBSATilingData &tilingData, uint32_t &maskElemSize);
    void SetMaskSize(const gert::StorageShape *attenMaskShape, AdaBSATilingData &tilingData);
    ge::graphStatus CheckShape(ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *queryShape,
        const gert::StorageShape *keyShape, const gert::StorageShape *valueShape, const gert::StorageShape *outShape,
        const gert::StorageShape *pseShiftShape, const gert::StorageShape *attenMaskShape);
    ge::graphStatus CheckBaseAPISupportScenarios(ContextParamsForAdaBSATiling &contextKeyParams);
    size_t GetAdaBSABaseApiWorkSpaceSize(uint32_t &blockDimToBeSet);
    ge::graphStatus TilingGetBaseApiTilingKeyAttentionAscendC(
        uint64_t &tilingKey, ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckBaseApiRequiredInput(ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckBaseApiOptionalInput(ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckBaseApiPse(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *pseShiftShape);
    void SetBaseApiTilingData(ContextParamsForAdaBSATiling &contextKeyParams, std::vector<int64_t> &actualSeqLengths,
        std::vector<int64_t> &actualSeqLengthsKV);
    void SetBaseApiSeqTilingData(ContextParamsForAdaBSATiling &contextKeyParams, std::vector<int64_t> &actualSeqLengths,
        std::vector<int64_t> &actualSeqLengthsKV);

    ge::graphStatus CheckBaseApiMaskBasic(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *pseShiftShape, bool isLongSeq, uint32_t batchSize);
    ge::graphStatus CheckBaseApiMaskVal(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *pseShiftShape, const std::pair<std::vector<int64_t>, std::string> maskShape);
    ge::graphStatus CheckBaseApiAlibiMask(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *pseShiftShape, uint32_t batchSize, int32_t maxSeqLen, int32_t maxKvSeqLen,
        uint32_t kvHead, bool compressHead);
    ge::graphStatus CheckBaseApiNormMask(ContextParamsForAdaBSATiling &contextKeyParams,
        const gert::StorageShape *pseShiftShape, int32_t maskType, uint32_t batchSize, int32_t maxSeqLen,
        int32_t maxKvSeqLen, bool compressHead);

    ge::graphStatus SetBaseApiPseInfo(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *pseShiftShape);
    void SetBaseApiOtherMaskInfo(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *pseShiftShape);
    ge::graphStatus SetBaseApiAlibiMaskInfo(
        ContextParamsForAdaBSATiling &contextKeyParams, const gert::StorageShape *pseShiftShape);
    ge::graphStatus AtbSplitBlock(ContextParamsForAdaBSATiling &contextKeyParams);
    uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum);
    bool CalcUBSize();
    void SetDataCopyTransposeTiling();
    void SetSoftMaxTiling();
    bool SetBmm1TilingInput(
        int64_t tmpS1BasicBlock, int64_t tmpS2BasicBlock, int64_t batch, matmul_tiling::MatmulApiTiling &bmm1);
    bool SetBmm2TilingInput(int64_t tmpS1BasicBlock, int64_t tmpS2BasicBlock, int64_t tmpDBasicBlock, int64_t batch,
        matmul_tiling::MatmulApiTiling &bmm2);
    bool SetMatMulTiling(int64_t tmpS1BasicBlock, int64_t tmpS2BasicBlock, int64_t tmpDBasicBlock, int64_t batch,
        matmul_tiling::MatmulApiTiling &bmm1, matmul_tiling::MatmulApiTiling &bmm2);
    bool SetMatMulTiling(int64_t tmpS1BasicBlock, int64_t tmpS2BasicBlock, int64_t tmpDBasicBlock, int64_t batch = 1);
    void CalcS1S2BasicBlock(const BufferNum &bufferNum);
    int64_t CalcMaxS1BasicBlockSize(int64_t actualD, const BufferNum &bufferNum);
    int64_t CalcMaxS2BasicBlockSize(const BufferNum &bufferNum, int64_t tmpS1BasicBlock);
    bool IsBasicBlockInSoftMax(const ge::Shape &shape);
    void GetBufferNum(BufferNum &bufferNum);
    void SetMultiBatchCoreParams();
    void MatchTemplate(uint32_t valueD);
    void SetTensorSizeParams();
    bool SetSparseStartIdx(const std::vector<int64_t> &sparseValidArray, AdaBSAMultiCoreParams &multiCoreParams);

    // TND新增
    bool InputLayoutIsTNDLike() const;
    int64_t GetTFromInputShape(const gert::StorageShape *shape) const;
    int64_t GetNFromInputShape(const gert::StorageShape *shape) const;
    int64_t GetTFromOutputShape(const gert::StorageShape *shape) const;
    int64_t GetNFromOutputShape(const gert::StorageShape *shape) const;
    void GetActualSeqLenData(int64_t inputIdx, std::array<int64_t, MAX_VAR_LEN_SEQ_LEN> &res, int64_t &actualLen);
    void SetMultiCoreParamsTND();
    void SetSparseParamsTND();
    bool InitSparseValidArrayTND(std::vector<int64_t> &sparseValidArray, int64_t bIdx);
    bool SetSparseStartIdxTND(const std::vector<int64_t> &sparseValidArray, AdaBSAMultiCoreParams &multiCoreParams);
    int64_t GetS2RealSize(uint8_t sparseType, int32_t bOutIdx, int64_t s1OutIdx);
    bool BalanceLoad(const std::vector<int64_t> &sparseValidArray, AdaBSAMultiCoreParams &multiCoreParams,
        std::vector<int64_t> &localValue, std::vector<int64_t> &sparseStartIdx);
    bool InitLoadValue(const std::vector<int64_t> &sparseValidArray, int64_t validAivNum, int64_t totalSize,
        const std::vector<int64_t> &sparseStartIdx, std::vector<int64_t> &localValue);
    ge::graphStatus CheckInputShapeWhenLayoutIsTND(ContextParamsForAdaBSATiling &contextKeyParams);
    ge::graphStatus CheckActSeqWhenLayoutIsTND(ContextParamsForAdaBSATiling &contextKeyParams);

  protected:
    ContextParamsForAdaBSATiling *contextKeyParamsPtr = nullptr;
    int64_t ubSizeRemain = 1;
    bool isSOuterNoTail = true;
    bool isSInnerNoTail = true;
    bool isDNoTail = true;
    bool enableKvAntiquant = false;
    bool enableMsd = false;
    bool enableQuantBF16 = false;
    bool enableMatmulNorm = false;
    bool enablePA = false;
    bool isKVHasPrefix = false;
    InputLayout inputLayout = InputLayout::BSH;
    ge::DataType inputType{ge::DT_FLOAT16};
    ge::DataType outputType{ge::DT_FLOAT16};
    ge::DataType intputKeyType{ge::DT_FLOAT16};
    ge::DataType intputValueType{ge::DT_FLOAT16};
    ge::DataType pseShiftElemType{ge::DT_FLOAT16};
    uint32_t dataTypeSize = FLOAT32SIZE;
    uint32_t coreNum = 0;
    uint32_t aivNum = 0;
    uint32_t aicNum = 0;
    uint32_t typeByteNum = 0;
    uint32_t outputTypeByteNum = 0;
    uint32_t softmaxTypeByteNum = 0;
    uint32_t pseShiftTypeByteNum = 0;
    uint32_t pseShiftElemSize = 0;
    uint32_t pseMaskMaxSize = 0;
    uint32_t pseShiftBatch = 0;
    uint32_t pseShiftS1 = 0;
    uint32_t pseShiftS2 = 0;
    uint32_t usePseShift = 0;
    uint32_t tmpS2 =
        0; // In the PA scenario, there is no S2 axis. Use the change amount to normalize the S2 length in both PA and non PA scenarios
    int32_t blockTableDim2 = 1;
    int32_t PABlockNumSum = 1;
    uint32_t maskTypeByteNum;
    uint32_t maxQuerySeq = 0;
    int64_t apiTmpSize = 1;
    uint32_t softmaxDataTypeNZ_ = FLOAT32SIZE;
    uint32_t softmaxDataTypeSize = FLOAT32SIZE; // BF16 calculates through FP32
    platform_ascendc::SocVersion curShortSocName;
    uint32_t dataTypeSize_ = 4;
    uint32_t layoutType = 0;
    uint32_t PAlayoutType = 0;
    platform_ascendc::PlatformAscendC ascendcPlatform;
    TilingMod tilingMod = TilingMod::CVSAME;
    SplitCoreMode splitCoreMode = SplitCoreMode::SPLIT_NBS_VECTOR;
    uint32_t splitD = 0;
    uint32_t splitS2 = 1; // It can only be 0 when the D axis is split
    uint64_t innerPrecise = HIGH_PERFORMANCE;
    size_t defaultSysWorkspaceSize;
    matmul_tiling::PlatformInfo ascendPlatformInfo;

    int64_t alignedS1 = 0;
    int64_t alignedS2 = 0;
    int64_t alignedD = 0;

    int64_t s1BasicBlock = 0;
    int64_t s2BasicBlock = 0;
    int64_t s1BasicBlockBest = 0;
    int64_t s1VecBasicBlock = 0;
    int64_t dBasicBlock = 0;
    int64_t batchBasic = 1LL;
    int64_t nRatio = 0;

    int64_t s1Size = 0;
    int64_t s2Size = 0;
    int64_t dSize = 0;
    int64_t valueDSize = 0;
    int64_t s1SparseValidSize = 0;
    int64_t s2SparseValidSize = 0;

    int64_t apiMaxUBSize = 0;

    bool atbRunFlag_ = false;
    bool mlaRunFlag_ = false;

    // TND新增
    int64_t realT1Size = 0;
    int64_t realT2Size = 0;
    std::array<int64_t, MAX_VAR_LEN_SEQ_LEN> actualSeqLenData;
    std::array<int64_t, MAX_VAR_LEN_SEQ_LEN> actualSeqLenKvData;
    int64_t accumS1 = 0;
    int64_t accumS2 = 0;
    int64_t bandIndex = 0;

    int64_t bSize = 0;
    int64_t gSize = 0;
    int64_t n1Size = 0;
    int64_t n2Size = 0;
    int64_t s1StrideSize = 0; // query Shape S inner axes, for bmm1
    int64_t s2StrideSize = 0; // key Shape S inner axes, for bmm1
    int64_t maxS1Val = 0;
    int64_t maxS2Val = 0;

    int64_t h1 = 0;
    int64_t h2 = 0;

    int64_t s2sizeLimitMax = 1024;
    int64_t accumS1BlockNum = 0;

    bool isSameAB = true;
    AdaBSABaseApiTilingData baseApiTilingData;
    AdaBSAMLAGeneralTilingData mlaTilingData;
};
// end of class AdaBlockSparseAttention
AdaBSA_EXTERN_C ge::graphStatus TilingAdaBSA(gert::TilingContext *context);
} // namespace optiling

#endif

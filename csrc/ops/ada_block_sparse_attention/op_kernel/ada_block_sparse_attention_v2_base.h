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

#ifndef ADA_BLOCK_SPARSE_ATTENTION_V2_BASE_H
#define ADA_BLOCK_SPARSE_ATTENTION_V2_BASE_H
#include <type_traits>

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matmul_intf.h"

using namespace matmul;

#define ADA_BSA_InitBuffer(para1, para2) \
    do { \
        pipe->InitBuffer(para1, para2); \
    } while (0)
#define ADA_BSA_InitQueue(para1, para2, para3) \
    do { \
        pipe->InitBuffer(para1, para2, para3); \
    } while (0)

enum class AdaBSALayout {
    BSH = 0,
    BNSD,
};

enum class MatMulType {
    MM_MDL = 0,
    MM_NORM,
    MM_IBSHARE_NORM,
    MM_PA,
    MM_SP,
};
enum Mode { HighPrecision, HighPerformance };

template <const MatMulType MM_TYPE> struct GetMatmulConfig {
    static constexpr MatmulConfig mmcfg_value = CFG_MDL;
    static constexpr bool ibshare_value = false;
};

template <> struct GetMatmulConfig<MatMulType::MM_MDL> {
    static constexpr MatmulConfig mmcfg_value = CFG_MDL;
    static constexpr bool ibshare_value = false;
};

template <> struct GetMatmulConfig<MatMulType::MM_NORM> {
    static constexpr MatmulConfig mmcfg_value = CFG_NORM;
    static constexpr bool ibshare_value = false;
};

template <> struct GetMatmulConfig<MatMulType::MM_IBSHARE_NORM> {
    static constexpr MatmulConfig mmcfg_value = CFG_IBSHARE_NORM;
    static constexpr bool ibshare_value = true;
};

template <> struct GetMatmulConfig<MatMulType::MM_PA> {
    static constexpr MatmulConfig mmcfg_value =
        GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, false);
    static constexpr bool ibshare_value = false;
};

template <> struct GetMatmulConfig<MatMulType::MM_SP> {
    static constexpr MatmulConfig mmcfg_value = GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1,
        false, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT, false);
    static constexpr bool ibshare_value = false;
};

template <AdaBSALayout L, typename T, typename O = T, typename K_T = T, typename V_T = T,
    Mode M = Mode::HighPerformance, const bool USE_SPARSE_INDEX = false, const bool hugeHeadDim = false,
    const MatMulType MM_TYPE_TMP = MatMulType::MM_SP, typename... Args>
struct AdaBSAType {
    using inputType = T;
    using outputType = O;
    using kInputType = K_T;
    using vInputType = V_T;
    static constexpr AdaBSALayout layout = L;
    static constexpr Mode calcMode = M;
    static constexpr MatMulType MM_TYPE = MM_TYPE_TMP;
    static constexpr MatmulConfig mmCFG = GetMatmulConfig<MM_TYPE>::mmcfg_value;
    static constexpr bool useSparseIndex = USE_SPARSE_INDEX;
};

constexpr static uint32_t NEGATIVE_MIN_VAULE_FP32 = 0xFF7FFFFF;
constexpr static uint32_t NEGATIVE_MIN_VAULE_FP16 = 0xC77FE000;
constexpr static uint32_t MM2_SINGLE_K_ALIGN_SIZE = 32;
constexpr static uint32_t SINGLE_PROCESS_SINNER_BMMTAIL_LIMIT = 32;
constexpr static uint32_t ADA_BSA_BUFFER_SIZE_BYTE_256B = 256;
constexpr static uint32_t ADA_BSA_TEMP_BUFFER_SIZE_BYTE = 64 * 1024;
constexpr static uint32_t BYTE_BLOCK_ADA_BSA = 32;
constexpr static uint32_t REPEAT_BLOCK_BYTE_ADA_BSA = 256;

#define TEMPLATE_LAYOUT template <AdaBSALayout layout = ADA_BSAT::layout>
#define TYPENAME_BSH_VOID typename std::enable_if<layout == AdaBSALayout::BSH, void>::type
#define TYPENAME_BNSD_VOID typename std::enable_if<layout == AdaBSALayout::BNSD, void>::type
#define TYPENAME_BSH_INT64 typename std::enable_if<layout == AdaBSALayout::BSH, int64_t>::type
#define TYPENAME_BNSD_INT64 typename std::enable_if<layout == AdaBSALayout::BNSD, int64_t>::type

struct FACoord {
    int32_t bIdx, nIdx, sOuterLoopIdx;
    int32_t sparseBlockCount, lastSparseBlockId;
};

// One 2048-token BMM inner tile contains at most sixteen 128-token KV blocks.
struct BitmapBmmTile {
    static constexpr int32_t CAPACITY = 16;
    int32_t blockIds[CAPACITY];
    int32_t blockCount;
    int32_t queryPadding;
};

struct BmmParam {
    uint32_t singleProcessSOuterSize;
    uint32_t singleProcessSInnerBmmTail;
    int64_t tensorBCoreOffset;
    uint64_t ptr;
    bool first;
    bool finally;
};

template <typename ADA_BSAT> class SparsePFAS1s2Bns1X910V2Base {
  public:
    __aicore__ inline SparsePFAS1s2Bns1X910V2Base(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
        __gm__ uint8_t *sparseMask, __gm__ uint8_t *sparseCount, __gm__ uint8_t *pseShift, __gm__ uint8_t *attenMask,
        __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *blocktable,
        __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *keySharedPrefix,
        __gm__ uint8_t *valueSharedPrefix, __gm__ uint8_t *actualSharedPrefixLen, __gm__ uint8_t *attentionOut,
        __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace, const AdaBSATilingData *__restrict tiling,
        __gm__ uint8_t *gmTiling, TPipe *tPipe);
    __aicore__ inline void Process();

    using FT = float;
    using T = typename ADA_BSAT::inputType;
    using V_T = typename ADA_BSAT::vInputType;
    using K_T = typename ADA_BSAT::kInputType;
    using O = typename ADA_BSAT::outputType;
    using mmBiasType = T;
    static constexpr bool FAST = ADA_BSAT::calcMode == Mode::HighPerformance;
    using mmOutputType = T; // typename AscendC::Conditional<FAST, half, float>::type;
    using computeType = half;
    using mm2OutputType = float;
    static constexpr FT BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0f;
    constexpr static uint32_t FP32_BLOCK_ELEMENT_NUM = 8;
    constexpr static bool EVEN_SPARSE = true; //
    constexpr static bool USE_SPARSE_INDEX = ADA_BSAT::useSparseIndex;

    template <class SRC_T>
    static __aicore__ void CopyND2NZ(const LocalTensor<SRC_T> &dst, const GlobalTensor<SRC_T> &src, int row, int col,
        int height, int width, uint32_t rowStride, int dstRows) {
        const int64_t srcOffset = static_cast<int64_t>(row) * rowStride + col;
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = height;
        nd2nzParams.dValue = width;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.dstNzC0Stride = Ceil(dstRows, BLOCK_CUBE) * BLOCK_CUBE;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        if constexpr (ADA_BSAT::layout == AdaBSALayout::BSH) {
            // srcDValue is a 16-bit element stride. Advance the GM base explicitly for wide BSND rows.
            if (rowStride > UINT16_MAX) {
                nd2nzParams.nValue = 1;
                nd2nzParams.srcDValue = width;
                constexpr uint32_t c0 = BYTE_BLOCK_ADA_BSA / sizeof(SRC_T);
                for (int i = 0; i < height; ++i) {
                    DataCopy(dst[i * c0], src[srcOffset + static_cast<int64_t>(i) * rowStride], nd2nzParams);
                }
                return;
            }
        }
        nd2nzParams.srcDValue = static_cast<uint16_t>(rowStride);
        DataCopy(dst, src[srcOffset], nd2nzParams);
    }

    template <class OutputType = half>
    static __aicore__ void DataCopyOutBmm1(const __gm__ void *gm, const LocalTensor<int8_t> &co1Local,
        const void *dataCopyOutParams, const uint64_t tilingPtr, const uint64_t dataPtr) {
        const DataCopyOutParams *param = reinterpret_cast<const DataCopyOutParams *>(dataCopyOutParams);
        QuantMode_t quantPre = QuantMode_t::F322BF16;
        if constexpr (IsSameType<OutputType, half>::value) {
            quantPre = QuantMode_t::F322F16;
        }
        // float tmp = 1.0;//0.0883883f;
        // uint64_t scale = static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&tmp));
        // set_quant_pre(scale);
        const auto nSize = static_cast<uint16_t>(param->cBurstNum * BLOCK_CUBE);
        const auto mSize = static_cast<uint16_t>(param->burstLen * 8 / 16);
        copy_matrix_cc_to_gm((__gm__ OutputType *)(gm), (__cc__ float *)(co1Local.GetPhyAddr()), 0, nSize, mSize, mSize,
            mSize, 3, quantPre, false, false, false);
    }

    static __aicore__ inline int32_t CallbackBlockCount(uint64_t data) {
        if constexpr (USE_SPARSE_INDEX) {
            return ((data >> 4) & 0xf) + 1;
        } else {
            return reinterpret_cast<const BitmapBmmTile *>(data)->blockCount;
        }
    }

    static __aicore__ inline int32_t CallbackBlockId(uint64_t data, int32_t index) {
        if constexpr (USE_SPARSE_INDEX) {
            GlobalTensor<int32_t> ids;
            ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(data >> 8));
            return ids.GetValue(index);
        } else {
            return reinterpret_cast<const BitmapBmmTile *>(data)->blockIds[index];
        }
    }

    static __aicore__ void bmm1CopyA1(const LocalTensor<int8_t> &aMatrix, const __gm__ void *gm, int row, int col,
        int useM, int useK, const uint64_t tilingPtr, const uint64_t dataPtr) {
        GlobalTensor<T> src;
        src.SetGlobalBuffer((__gm__ T *)gm);
        //! useM aligned 16
        LocalTensor<T> dst = aMatrix.template ReinterpretCast<T>();
        int32_t padding;
        if constexpr (USE_SPARSE_INDEX) {
            padding = static_cast<int32_t>(dataPtr & 0xf);
        } else {
            padding = reinterpret_cast<const BitmapBmmTile *>(dataPtr)->queryPadding;
        }
        auto realM = useM - padding;
        const uint32_t rowStride =
            ADA_BSAT::layout == AdaBSALayout::BSH ? static_cast<uint32_t>(tilingPtr >> 32) : useK;
        CopyND2NZ(dst, src, row * useM, col * useK, realM, useK, rowStride, useM);
        // if (realM < useM) {no problem}
    }

    static __aicore__ void bmm1CopyB1Sparse(const LocalTensor<int8_t> &bMatrix, const __gm__ void *gm, int row, int col,
        int useK, int useN, const uint64_t tilingPtr, const uint64_t dataPtr) {
        // tilingData
        constexpr int32_t sparseBlockSize = 128; // bmmTiling.baseM;
        constexpr int32_t baseK = 128; //bmmTiling.baseK;
        constexpr int32_t baseN = 128; //bmmTiling.baseN;
        const uint32_t rowStride = ADA_BSAT::layout == AdaBSALayout::BSH ? static_cast<uint32_t>(tilingPtr) : baseK;

        int32_t copyFinishRowCnt = 0;
        int32_t copyRowCnt = sparseBlockSize;
        constexpr int32_t colElementCnt = 32 / sizeof(K_T);
        GlobalTensor<K_T> src;
        src.SetGlobalBuffer((__gm__ K_T *)gm);
        LocalTensor<K_T> dst = bMatrix.template ReinterpretCast<K_T>();
        const int32_t copyBlockCnt = CallbackBlockCount(dataPtr);
        const int32_t copyingXthBlock = col;
        const int32_t offsetInBlock = 0;
        int32_t realXth = copyingXthBlock < copyBlockCnt - 1 ? copyingXthBlock : copyBlockCnt - 1;
        int32_t sparseBlockId = CallbackBlockId(dataPtr, realXth);
        if constexpr (EVEN_SPARSE) {
            bool cond = (copyBlockCnt & 1) && (copyingXthBlock == copyBlockCnt - 1);
            sparseBlockId = cond ? -1 : sparseBlockId;
        }
        int32_t realkvS2Offset = offsetInBlock + sparseBlockId * sparseBlockSize; // kv s2 offset
        // copyRowCnt = sparseBlockSize - offsetInBlock;
        if (copyFinishRowCnt + copyRowCnt > useN) {
            copyRowCnt = useN - copyFinishRowCnt;
        }
        if (sparseBlockId >= 0) {
            CopyND2NZ(dst[copyFinishRowCnt * colElementCnt], src, realkvS2Offset, row * baseK, copyRowCnt, useK,
                rowStride, useN);
        }
    }

    static __aicore__ void bmm2CopyB1Sparse(const LocalTensor<int8_t> &bMatrix, const __gm__ void *gm, int row, int col,
        int useK, int useN, const uint64_t tilingPtr, const uint64_t dataPtr) {
        constexpr int32_t sparseBlockSize = 128; //bmmTiling.baseM;
        constexpr int32_t baseK = 96; //bmmTiling.baseK;
        constexpr int32_t baseN = 128 + BLOCK_CUBE;
        constexpr int32_t N = 128; //baseN - BLOCK_CUBE;// bmmTiling.N;
        const uint32_t rowStride = ADA_BSAT::layout == AdaBSALayout::BSH ? static_cast<uint32_t>(tilingPtr) : N;

        int32_t copyXthRowOfKvConcat = row * baseK;
        int32_t copyFinishRowCnt = 0;
        int32_t copyRowCnt = 0;

        constexpr int32_t colElementCnt = 32 / sizeof(V_T);
        LocalTensor<V_T> dst = bMatrix.template ReinterpretCast<V_T>();
        GlobalTensor<V_T> src;
        src.SetGlobalBuffer((__gm__ V_T *)gm);
        const int32_t copyBlockCnt = CallbackBlockCount(dataPtr);
        const auto kAlign = (useK + colElementCnt - 1) / colElementCnt * colElementCnt;
        while (copyFinishRowCnt < useK) {
            int32_t copyingXthBlock = copyXthRowOfKvConcat / sparseBlockSize;
            int32_t offsetInBlock = copyXthRowOfKvConcat - copyingXthBlock * sparseBlockSize;
            auto realXth = copyingXthBlock < copyBlockCnt - 1 ? copyingXthBlock : copyBlockCnt - 1;
            int32_t sparseBlockId = CallbackBlockId(dataPtr, realXth);
            if constexpr (EVEN_SPARSE) {
                bool cond = (copyBlockCnt & 1) && (copyingXthBlock == copyBlockCnt - 1);
                sparseBlockId = cond ? -1 : sparseBlockId;
            }
            int32_t realkvS2Offset = offsetInBlock + sparseBlockId * sparseBlockSize;
            copyRowCnt = sparseBlockSize - offsetInBlock;
            if (copyFinishRowCnt + copyRowCnt > useK) {
                copyRowCnt = useK - copyFinishRowCnt;
            }
            if (sparseBlockId >= 0) {
                CopyND2NZ(dst[copyFinishRowCnt * colElementCnt], src, realkvS2Offset, col * (baseN - BLOCK_CUBE),
                    copyRowCnt, N, rowStride, useK);
            } else {
                // A masked weight is zero, but a stale NaN in its V row would still propagate in P * V.
                InitConstValue(dst[copyFinishRowCnt * colElementCnt],
                    {N / colElementCnt, static_cast<uint16_t>(copyRowCnt), static_cast<uint16_t>(kAlign - copyRowCnt),
                        static_cast<V_T>(0)});
            }
            copyFinishRowCnt += copyRowCnt;
            copyXthRowOfKvConcat += copyRowCnt;
        }
        InitConstValue(dst[kAlign * N], {1, (uint16_t)kAlign, 0, (V_T)1});
    }

    template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
    static __aicore__ inline constexpr MatmulApiStaticTiling GetBmm1ConstantCFG() {
        constexpr MatmulShapeParams shapeParams = {128, //MAX_M,
            2048, //MAX_N,
            128, // MAX_K,
            128, //BASE_M,
            128, //BASE_N,
            128}; //BASE_K

        MatmulConfig mmCFG = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(shapeParams);
        constexpr bool enUnitFlag = true; // false
        mmCFG.enUnitFlag = enUnitFlag;
        mmCFG.iterateOrder = IterateOrder::ORDER_M;
        mmCFG.scheduleType = ScheduleType::OUTER_PRODUCT;
        auto constantCFG = AscendC::GetMatmulApiTiling<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mmCFG);
        constantCFG.isBias = false;
        constantCFG.depthA1 = 2;
        constantCFG.depthB1 = 8;
        constantCFG.stepKa = 1;
        constantCFG.stepKb = 1;
        constantCFG.stepM = 1;
        constantCFG.stepN = 4;
        constantCFG.dbL0A = 2;
        constantCFG.dbL0B = 2;
        if constexpr (!enUnitFlag) {
            constantCFG.dbL0C = 2;
        }
        return constantCFG;
    }

    template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
    static __aicore__ inline constexpr MatmulApiStaticTiling GetBmm2ConstantCFG() {
        constexpr MatmulShapeParams shapeParams = {128, //MAX_M,
            128 + BLOCK_CUBE, //MAX_N,
            2048, // MAX_K,
            128, //BASE_M,
            128 + BLOCK_CUBE, //BASE_N,
            96}; //BASE_K

        MatmulConfig mmCFG = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(shapeParams);
        mmCFG.enUnitFlag = true;
        mmCFG.isEnableChannelSplit = true;
        auto constantCFG = AscendC::GetMatmulApiTiling<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mmCFG);
        constantCFG.isBias = false;
        constantCFG.depthA1 = 8;
        constantCFG.depthB1 = 8;
        constantCFG.stepKa = 4;
        constantCFG.stepKb = 4;
        constantCFG.stepM = 1;
        constantCFG.stepN = 1;
        constantCFG.dbL0A = 2;
        constantCFG.dbL0B = 2;
        return constantCFG;
    }

    using a1Type = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
    using b1Type = MatmulType<TPosition::GM, CubeFormat::ND, T, true>;
    using bias1Type = MatmulType<TPosition::GM, CubeFormat::ND, mmBiasType>;
    using c1Type = MatmulType<TPosition::GM, CubeFormat::NZ, mmOutputType>;
    static constexpr auto bmm1cfg = GetBmm1ConstantCFG<a1Type, b1Type, c1Type, bias1Type>();

    using PACBmm1 = MatmulImpl<a1Type, b1Type, c1Type, bias1Type, bmm1cfg,
        matmul::MatmulCallBackFunc<DataCopyOutBmm1, bmm1CopyA1, bmm1CopyB1Sparse>>;

    PACBmm1 bmm1;
    using a2Type = MatmulType<TPosition::GM, CubeFormat::NZ, V_T, false>;
    using b2Type = MatmulType<TPosition::GM, CubeFormat::ND, V_T, false>;
    using bias2Type = MatmulType<TPosition::GM, CubeFormat::ND, mmBiasType>;
    using c2Type = MatmulType<TPosition::GM, CubeFormat::NZ, mm2OutputType>;
    static constexpr auto bmm2cfg = GetBmm2ConstantCFG<a2Type, b2Type, c2Type, bias2Type>();
    using PACBmm2 = MatmulImpl<a2Type, b2Type, c2Type, bias2Type, bmm2cfg,
        matmul::MatmulCallBackFunc<nullptr, nullptr, bmm2CopyB1Sparse>>; //
    PACBmm2 bmm2;

  protected:
    const AdaBSATilingData *__restrict tilingData;
    TPipe *pipe;

    TQue<QuePosition::VECOUT, 1> Bmm1Queue;
    TBuf<> tmpBuff;
    TBuf<> bmm2preBuff;
    TBuf<> softmaxExpBuf;
    TBuf<> softmaxMaxBuf;
    TBuf<> bitmapMsgBuf;

    event_t bmm1ResCopyInEvent[2];
    event_t bmm1ResCopyOutEvent[2];

    int32_t softmaxSouterStepLen = 16;
    uint32_t singleProcessSInnerSize = 2048;
    bool causal = false;
    uint32_t batchSize = 0;
    uint32_t sparseBlockSize = 0;

    LocalTensor<mm2OutputType> preBmm2Ub;
    LocalTensor<int32_t> msgUb;

    LocalTensor<computeType> mmResUb[2];
    LocalTensor<computeType> softmaxMaxUb;
    LocalTensor<float> softmaxExpUb;

    __gm__ uint8_t *key_ptr;
    __gm__ uint8_t *value_ptr;

    GlobalTensor<int32_t> sparseBlockCountGm;
    GlobalTensor<T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<V_T> valueGm;
    GlobalTensor<int8_t> sparseMaskGm;
    GlobalTensor<int32_t> sparseIndexGm;
    GlobalTensor<O> attentionOutGm;
    GlobalTensor<int64_t> actualSeqLengthsGm;
    GlobalTensor<int64_t> actualSeqLengthsKVGm;
    GlobalTensor<FT> workspaceGm;

    GlobalTensor<mmOutputType> bmm1ResGmDb[2];
    GlobalTensor<V_T> softmaxResGmDb[2];
    GlobalTensor<mm2OutputType> bmm2ResGmDb[2];
    GlobalTensor<FT> softmaxExpGmDb[2];
    // Rotate task descriptors while cube and vector work on different Q blocks.
    static constexpr int32_t TASK_MAILBOX_COUNT = 3;
    GlobalTensor<int32_t> taskMailboxes[TASK_MAILBOX_COUNT];

    int64_t tmp_block_idx = 0;
    uint32_t s2InCurrentBatch = 0;
    uint32_t singleProcessSOuterSizeWhole = 128;
    uint32_t singleProcessSOuterSizeTail = 0;
    uint32_t spmTmpSize = 0;
    uint32_t headNumRatio = 0;
    uint32_t headNumSize = 0;
    uint32_t headSize = 0;
    uint32_t bmm2ColCount = 128 + 16;
    uint32_t sparseMaskS1Size = 0;
    uint32_t sparseMaskS2Size = 0;
    uint32_t sparseMaskTotalSize = 0;
    uint32_t MultiHeadQ = 0;
    uint32_t MultiHeadKV = 0;
    // uint32_t bmm1Ka;
    // uint32_t bmm2Kb;

    bool isGlobalFirstCompute;
    bool isActualLenDimsNull;
    bool isActualLenDimsKVNull;
    int64_t actualSeqLengthKVPerBatch = 0;
    int64_t actualSeqLengthPerBatch = 0;
    uint32_t sOuterBlockNum = 0;
    uint32_t isKvContinuous = 0;

    FACoord coords[2];
    BmmParam bmmParams[2];
    // BMM2 consumes the preceding BMM1 tile while the other slot is being prepared.
    BitmapBmmTile bitmapTiles[2];
    int32_t nextBitmapBlock;
    int64_t subIdx;
    int64_t attentionOutOffsetLast = 0;
    uint32_t lastOutputRows = 0;
    int bmmPingpong = 0;
    FT scaleValue = 1.0f;
    bool isBSNDOut;
    bool firstUpdateO = true;

    static constexpr uint32_t MAX_BLOCK_SIZE = 128;
    static constexpr uint32_t MSG_SIZE = 16;

    __aicore__ inline void InitEachCoreWorkspace(uint32_t coreIdx, int32_t blockNum) {
        this->spmTmpSize = 0;
        constexpr int reuseWorkspaceRatio = 2;
        int64_t mm1ResSize = 128 * 2048;
        mm1ResSize = mm1ResSize * sizeof(mmOutputType) / sizeof(FT);
        int64_t mm2ResSize = 128 * this->headSize * 2;

        this->bmm1ResGmDb[0].SetGlobalBuffer(
            (__gm__ mmOutputType *)this
                ->workspaceGm[blockNum * this->spmTmpSize + coreIdx * mm1ResSize * reuseWorkspaceRatio]
                .GetPhyAddr());
        this->bmm1ResGmDb[1].SetGlobalBuffer(
            (__gm__ mmOutputType *)this
                ->workspaceGm[blockNum * this->spmTmpSize + coreIdx * mm1ResSize * reuseWorkspaceRatio + mm1ResSize]
                .GetPhyAddr());

        // same addr with bmm1ResGmDb
        this->softmaxResGmDb[0].SetGlobalBuffer(
            (__gm__ V_T *)this->workspaceGm[blockNum * this->spmTmpSize + coreIdx * mm1ResSize * reuseWorkspaceRatio]
                .GetPhyAddr());
        this->softmaxResGmDb[1].SetGlobalBuffer(
            (__gm__ V_T *)this
                ->workspaceGm[blockNum * this->spmTmpSize + coreIdx * mm1ResSize * reuseWorkspaceRatio + mm1ResSize]
                .GetPhyAddr());

        int64_t buff_offset = blockNum * (this->spmTmpSize + mm1ResSize * reuseWorkspaceRatio);
        this->bmm2ResGmDb[0].SetGlobalBuffer(
            (__gm__ mm2OutputType *)this->workspaceGm[buff_offset + coreIdx * mm2ResSize * reuseWorkspaceRatio]
                .GetPhyAddr());
        this->bmm2ResGmDb[1].SetGlobalBuffer(
            (__gm__ mm2OutputType *)this
                ->workspaceGm[buff_offset + coreIdx * mm2ResSize * reuseWorkspaceRatio + mm2ResSize]
                .GetPhyAddr());
        buff_offset += blockNum * mm2ResSize * reuseWorkspaceRatio;

        for (int32_t slot = 0; slot < TASK_MAILBOX_COUNT; ++slot) {
            const int64_t offset = buff_offset + (coreIdx * TASK_MAILBOX_COUNT + slot) * MSG_SIZE;
            taskMailboxes[slot].SetGlobalBuffer((__gm__ int32_t *)this->workspaceGm[offset].GetPhyAddr());
        }
    }

    __aicore__ inline void StoreLastOutParam(int taskPingpong) {
        const auto &coord = this->coords[taskPingpong];
        this->lastOutputRows = coord.sOuterLoopIdx == this->sOuterBlockNum - 1 ? this->singleProcessSOuterSizeTail
                                                                               : this->singleProcessSOuterSizeWhole;
        this->attentionOutOffsetLast = this->CalcAttenOutOffset(coord.bIdx, coord.nIdx, coord.sOuterLoopIdx);
    }

    __aicore__ inline void SetTaskCoord(
        int32_t pingpong, int32_t b, int32_t n, int32_t s, int32_t sparseBlockCount, int32_t lastSparseBlockId = -1) {
        auto eid_vs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eid_vs);
        WaitFlag<HardEvent::V_S>(eid_vs);
        msgUb.SetValue(0, b);
        msgUb.SetValue(1, n);
        msgUb.SetValue(2, s);
        if (b >= 0) {
            msgUb.SetValue(3, sparseBlockCount);
            msgUb.SetValue(4, lastSparseBlockId);
            this->coords[pingpong].lastSparseBlockId = lastSparseBlockId;
            this->coords[pingpong].sparseBlockCount = sparseBlockCount;
            this->coords[pingpong].bIdx = b;
            this->coords[pingpong].nIdx = n;
            this->coords[pingpong].sOuterLoopIdx = s;
        }
        eid_vs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eid_vs);
        WaitFlag<HardEvent::S_V>(eid_vs);
        Adds(msgUb, msgUb, 0, MSG_SIZE);
    }

    __aicore__ inline void Task2AIC(int mailbox) {
        auto eid = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eid);
        WaitFlag<HardEvent::V_MTE3>(eid);
        DataCopy(this->taskMailboxes[mailbox], msgUb, MSG_SIZE);
        eid = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eid);
        WaitFlag<HardEvent::MTE3_V>(eid);
    }

    __aicore__ inline void EmptyOutput(int32_t batch, int32_t head, int32_t qBlock) {
        const uint32_t rows =
            qBlock == this->sOuterBlockNum - 1 ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSizeWhole;
        const uint32_t split = (rows + 1) / 2;
        const uint32_t first = this->subIdx == 0 ? 0 : split;
        const uint32_t count = this->subIdx == 0 ? split : rows - split;
        if (count == 0) {
            return;
        }

        const int64_t offset = this->CalcAttenOutOffset(batch, head, qBlock);

        // Borrow the second softmax slot between tasks. InitOutput requires unallocated UB.
        pipe_barrier(PIPE_ALL);
        auto zeroBits = this->mmResUb[1].template ReinterpretCast<uint16_t>();
        const uint32_t rowElements = Align<uint32_t>(this->headSize, BYTE_BLOCK_ADA_BSA / sizeof(O));
        const uint32_t capacity = zeroBits.GetSize() / rowElements;
        const uint32_t chunk = count < capacity ? count : capacity;
        Duplicate(zeroBits, static_cast<uint16_t>(0), chunk * rowElements);
        auto event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);

        const auto zeros = zeroBits.template ReinterpretCast<O>();
        for (uint32_t row = 0; row < count; row += chunk) {
            const uint32_t nrows = count - row < chunk ? count - row : chunk;
            StoreOutputRows(offset, first + row, nrows, zeros);
        }
        // Finish all reads from the borrowed slot before its next vector or DMA writer.
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void StoreBmmParam(int pingpong, uint32_t singleProcessSOuterSize,
        uint32_t singleProcessSInnerBmmTail, int64_t tensorBCoreOffset, uint64_t ptr, bool first, bool fin) {
        this->bmmParams[pingpong].singleProcessSOuterSize = singleProcessSOuterSize;
        this->bmmParams[pingpong].singleProcessSInnerBmmTail = singleProcessSInnerBmmTail;
        this->bmmParams[pingpong].tensorBCoreOffset = tensorBCoreOffset;
        this->bmmParams[pingpong].ptr = ptr;
        this->bmmParams[pingpong].first = first;
        this->bmmParams[pingpong].finally = fin;
    }

    __aicore__ inline int64_t CalMultiSeqOffset(int sIdx) {
        int64_t multiSeqOffset = 0;
        int64_t queryLeftpaddingSize = 0; // this->GetQueryLeftPaddingSize(sIdx);
        if constexpr (ADA_BSAT::layout == AdaBSALayout::BNSD) {
            multiSeqOffset = (int64_t)sIdx * this->tilingData->adaBSABaseParams.seqSize * (int64_t)this->MultiHeadQ +
                queryLeftpaddingSize * (int64_t)this->headSize; // BNSD
        } else {
            multiSeqOffset = (int64_t)sIdx * this->tilingData->adaBSABaseParams.seqSize * (int64_t)this->MultiHeadQ +
                queryLeftpaddingSize * (int64_t)this->MultiHeadQ; // BSH
        }

        return multiSeqOffset;
    }

    TEMPLATE_LAYOUT
    __aicore__ inline TYPENAME_BSH_VOID LoopSOuterOffsetInit(int64_t seqListOffsetSize, int sIdx, int batchNOffset,
        int sOuterLoopIdx, int64_t &tensorACoreOffset, int64_t &tensorBCoreOffset) {
        int64_t queryLeftpaddingSize = 0;
        int64_t kvLeftPaddingSize = 0;
        tensorACoreOffset = seqListOffsetSize +
            static_cast<int64_t>(sOuterLoopIdx) * this->singleProcessSOuterSizeWhole * MultiHeadQ +
            static_cast<int64_t>(batchNOffset) * this->headSize;
        int64_t seqInnerOffsetSize;
        if (this->tilingData->adaBSABaseParams.isKVHasLeftPadding) {
            seqInnerOffsetSize =
                ((int64_t)sIdx * (int64_t)tilingData->adaBSABaseParams.seqInnerSize + kvLeftPaddingSize) *
                (int64_t)MultiHeadKV;
        } else if (this->isKvContinuous == 1) {
            // This is the offset required from the GM of KV to the starting address of each batch. Each batch needs to be offset by the length of the entire previous batch.
            seqInnerOffsetSize = tilingData->adaBSABaseParams.seqSize == tilingData->adaBSABaseParams.seqInnerSize
                ? (seqListOffsetSize - (queryLeftpaddingSize * (int64_t)MultiHeadQ)) / headNumRatio
                : (int64_t)sIdx * (int64_t)tilingData->adaBSABaseParams.seqInnerSize * (int64_t)MultiHeadKV;
        } else {
            // In the KV Tensorist scenario, we can directly set the GM of KV to the start address of the current batch, so the offset is always 0.
            seqInnerOffsetSize = 0;
        }
        tensorBCoreOffset = (int64_t)seqInnerOffsetSize + batchNOffset / headNumRatio * this->headSize;
    }

    TEMPLATE_LAYOUT
    __aicore__ inline TYPENAME_BNSD_VOID LoopSOuterOffsetInit(int64_t seqListOffsetSize, int sIdx, int batchNOffset,
        int sOuterLoopIdx, int64_t &tensorACoreOffset, int64_t &tensorBCoreOffset) {
        uint64_t head_stride_q = this->headSize * tilingData->adaBSABaseParams.seqSize;
        uint32_t head_stride_kv;
        if (this->isKvContinuous == 1) {
            head_stride_kv = this->headSize * tilingData->adaBSABaseParams.seqInnerSize;
        } else {
            head_stride_kv = this->headSize * s2InCurrentBatch;
        }
        uint32_t seq_stride = this->headSize;

        int64_t queryLeftpaddingSize = 0;
        int64_t kvLeftPaddingSize = 0;
        tensorACoreOffset = (int64_t)seqListOffsetSize + batchNOffset * (int64_t)head_stride_q +
            sOuterLoopIdx * this->singleProcessSOuterSizeWhole * (int64_t)seq_stride;
        int64_t seqInnerOffsetSize;
        if (this->isKvContinuous == 1) {
            seqInnerOffsetSize = tilingData->adaBSABaseParams.seqSize == tilingData->adaBSABaseParams.seqInnerSize
                ? (seqListOffsetSize - (queryLeftpaddingSize * (int64_t)seq_stride)) / (int64_t)headNumRatio
                : (int64_t)sIdx * (int64_t)head_stride_kv * (int64_t)headNumSize / (int64_t)headNumRatio;
        } else {
            seqInnerOffsetSize = 0;
        }
        tensorBCoreOffset =
            (int64_t)seqInnerOffsetSize + (int64_t)batchNOffset / (int64_t)headNumRatio * (int64_t)head_stride_kv;
    }

    __aicore__ inline int64_t OutputRowStride() const { return this->isBSNDOut ? this->MultiHeadQ : this->headSize; }

    __aicore__ inline int64_t CalcAttenOutOffset(int batch, int head, int qBlock) {
        const int64_t seq = this->tilingData->adaBSABaseParams.seqSize;
        const int64_t headStride = this->isBSNDOut ? this->headSize : seq * this->headSize;
        const int64_t row = static_cast<int64_t>(qBlock) * this->singleProcessSOuterSizeWhole;
        return this->CalMultiSeqOffset(batch) + head * headStride + row * OutputRowStride();
    }

    __aicore__ inline void StoreOutputRows(
        int64_t tileOffset, uint32_t first, uint32_t count, const LocalTensor<O> &values) {
        const int64_t stride = OutputRowStride();
        const uint32_t rowBytes = this->headSize * sizeof(O);
        auto destination = this->attentionOutGm[tileOffset + first * stride];
        if (stride == this->headSize && rowBytes % BYTE_BLOCK_ADA_BSA == 0) {
            DataCopy(destination, values, count * this->headSize);
        } else {
            const DataCopyExtParams copy{static_cast<uint16_t>(count), rowBytes, 0,
                static_cast<uint32_t>((stride - this->headSize) * sizeof(O)), 0};
            DataCopyPad(destination, values, copy);
        }
    }

    __aicore__ inline void InitTensorSize() {
        this->sparseMaskS2Size = tilingData->adaBSABaseParams.sparseMaskS2;
        this->sparseMaskS1Size = tilingData->adaBSABaseParams.sparseMaskS1;
        this->sparseBlockSize = tilingData->adaBSABaseParams.sparseSize;
        this->headNumRatio = tilingData->adaBSABaseParams.headNumRatio; // gqa
        this->headNumSize = tilingData->adaBSABaseParams.headNumSize; // qheadnum
        this->headSize = tilingData->adaBSABaseParams.headSize; // headdim
        this->isKvContinuous = tilingData->adaBSABaseParams.isKvContinuous;
        this->causal = tilingData->adaBSABaseParams.causal > 0 ? true : false;
        this->batchSize = tilingData->adaBSABaseParams.batchSize;
        this->scaleValue = this->tilingData->adaBSABaseParams.scaleValue;
        this->sparseMaskTotalSize = batchSize * this->headNumSize * this->sparseMaskS2Size * this->sparseMaskS1Size;
        this->singleProcessSOuterSizeWhole = tilingData->adaBSASingleCoreParams.singleProcessSOuterSize;
        this->MultiHeadQ = this->headSize * tilingData->adaBSABaseParams.headNumSize; // qH
        this->MultiHeadKV = MultiHeadQ / headNumRatio; // kvH
        this->bmm2ColCount = (this->headSize + BLOCK_CUBE);
        this->isBSNDOut = (ADA_BSAT::layout == AdaBSALayout::BSH) ||
            (ADA_BSAT::layout == AdaBSALayout::BNSD && this->tilingData->adaBSABaseParams.isBSNDOut == 1);
    }

    __aicore__ inline void GetSingleCoreParam(int sIdx) {
        int64_t actualSeqLengthPerBatch = 0;
        int64_t actualSeqLengthKVPerBatch = 0;
        if (isActualLenDimsNull) {
            actualSeqLengthPerBatch = tilingData->adaBSABaseParams.seqSize;
        } else {
            actualSeqLengthPerBatch = (tilingData->adaBSABaseParams.actualSeqLengthsSize == 1)
                ? actualSeqLengthsGm.GetValue(0)
                : actualSeqLengthsGm.GetValue(sIdx);
        }
        if (isActualLenDimsKVNull) {
            actualSeqLengthKVPerBatch = tilingData->adaBSABaseParams.seqInnerSize;
        } else {
            actualSeqLengthKVPerBatch = (tilingData->adaBSABaseParams.actualSeqLengthsKVSize == 1)
                ? actualSeqLengthsKVGm.GetValue(0)
                : actualSeqLengthsKVGm.GetValue(sIdx);
        }

        singleProcessSOuterSizeTail = (actualSeqLengthPerBatch % singleProcessSOuterSizeWhole != 0)
            ? actualSeqLengthPerBatch % singleProcessSOuterSizeWhole
            : singleProcessSOuterSizeWhole;
        this->actualSeqLengthPerBatch = actualSeqLengthPerBatch;
        this->actualSeqLengthKVPerBatch = actualSeqLengthKVPerBatch;
        this->sOuterBlockNum = (this->actualSeqLengthPerBatch + this->singleProcessSOuterSizeWhole - 1) /
            this->singleProcessSOuterSizeWhole;
    }

    __aicore__ inline int32_t BitmapWidth() const {
        const uint32_t blocks = (this->actualSeqLengthKVPerBatch + this->sparseBlockSize - 1) / this->sparseBlockSize;
        return blocks < this->sparseMaskS2Size ? blocks : this->sparseMaskS2Size;
    }

    __aicore__ inline int32_t NextBitmapId(uint64_t rowOffset, int32_t &cursor, int32_t end) const {
        while (cursor < end) {
            const int32_t id = cursor++;
            if (this->sparseMaskGm.GetValue(rowOffset + id) != 0) {
                return id;
            }
        }
        return -1;
    }

    __aicore__ inline int32_t SparseTokenCount(int32_t blockCount, int32_t lastBlock) const {
        const int32_t tail = this->actualSeqLengthKVPerBatch % this->sparseBlockSize;
        const bool includesTail = tail != 0 && lastBlock == this->actualSeqLengthKVPerBatch / this->sparseBlockSize;
        const int32_t paddingBlocks = EVEN_SPARSE ? (blockCount & 1) : 0;
        return (blockCount + paddingBlocks) * this->sparseBlockSize - (includesTail ? this->sparseBlockSize - tail : 0);
    }

    __aicore__ inline uint64_t SparseTableRow(uint32_t batch, uint32_t head, uint32_t qTile) const {
        const uint64_t batchHead = static_cast<uint64_t>(batch) * this->headNumSize + head;
        const uint64_t sparseRow =
            static_cast<uint64_t>(qTile) * this->singleProcessSOuterSizeWhole / this->sparseBlockSize;
        return batchHead * this->sparseMaskS1Size + sparseRow;
    }

    __aicore__ inline void InitUb() {
        constexpr auto softmaxMaxSize = 4 * 128;
        ADA_BSA_InitBuffer(softmaxExpBuf, softmaxMaxSize);
        ADA_BSA_InitBuffer(softmaxMaxBuf, softmaxMaxSize);
        ADA_BSA_InitQueue(Bmm1Queue, 2, 64 * 1024);
        ADA_BSA_InitBuffer(tmpBuff, 10 * 1024); //10k
        // Each AIV holds half a Q block, including the denominator columns of P * [V, 1].
        ADA_BSA_InitBuffer(bmm2preBuff, (MAX_BLOCK_SIZE / 2) * bmm2ColCount * sizeof(mm2OutputType));

        if constexpr (USE_SPARSE_INDEX) {
            msgUb = tmpBuff.Get<int32_t>();
        } else {
            ADA_BSA_InitBuffer(bitmapMsgBuf, MSG_SIZE * sizeof(int32_t));
            msgUb = bitmapMsgBuf.template Get<int32_t>();
        }
        preBmm2Ub = bmm2preBuff.template Get<mm2OutputType>();
        this->softmaxExpUb = this->softmaxExpBuf.template Get<float>();
        this->softmaxMaxUb = this->softmaxMaxBuf.template Get<computeType>();
    }
};

template <typename ADA_BSAT>
__aicore__ inline void SparsePFAS1s2Bns1X910V2Base<ADA_BSAT>::Init(__gm__ uint8_t *query, __gm__ uint8_t *key,
    __gm__ uint8_t *value, __gm__ uint8_t *sparseMask, __gm__ uint8_t *sparseCount, __gm__ uint8_t *pseShift,
    __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKV,
    __gm__ uint8_t *blocktable, __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize,
    __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix, __gm__ uint8_t *actualSharedPrefixLen,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
    const AdaBSATilingData *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe) {
    tmp_block_idx = GetBlockIdx();
    tilingData = tiling;
    key_ptr = key;
    value_ptr = value;
    pipe = tPipe;
    InitTensorSize();
    queryGm.SetGlobalBuffer((__gm__ T *)query);
    sparseMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(sparseMask));
    sparseIndexGm.SetGlobalBuffer((__gm__ int32_t *)sparseMask);
    sparseBlockCountGm.SetGlobalBuffer((__gm__ int32_t *)sparseCount);
    attentionOutGm.SetGlobalBuffer((__gm__ O *)attentionOut);
    workspaceGm.SetGlobalBuffer((__gm__ FT *)(workspace));

    keyGm.SetGlobalBuffer((__gm__ K_T *)key_ptr);
    valueGm.SetGlobalBuffer((__gm__ V_T *)value_ptr);

    isActualLenDimsNull = true;
    isActualLenDimsKVNull = true;
    if (!tilingData->adaBSABaseParams.isActualSeqLengthsNull) {
        actualSeqLengthsGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengths, tilingData->adaBSABaseParams.batchSize);
        isActualLenDimsNull = false;
    }
    if (!tilingData->adaBSABaseParams.isActualSeqLengthsKVNull) {
        actualSeqLengthsKVGm.SetGlobalBuffer(
            (__gm__ int64_t *)actualSeqLengthsKV, tilingData->adaBSABaseParams.batchSize);
        isActualLenDimsKVNull = false;
    }

    if ASCEND_IS_AIV {
        InitUb();
    } else if constexpr (ADA_BSAT::layout == AdaBSALayout::BSH) {
        // Callback tilingPtr carries both BSND row strides; dataPtr still carries the sparse tile metadata.
        const uint64_t rowStrides = (static_cast<uint64_t>(MultiHeadQ) << 32) | MultiHeadKV;
        bmm1.SetUserDefInfo(rowStrides);
        bmm2.SetUserDefInfo(rowStrides);
    }
    isGlobalFirstCompute = true;
}

#endif

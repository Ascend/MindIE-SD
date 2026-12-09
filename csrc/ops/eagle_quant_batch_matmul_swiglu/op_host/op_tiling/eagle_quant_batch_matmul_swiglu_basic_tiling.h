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
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file eagle_quant_batch_matmul_swiglu_basic_tiling.h
 * \brief
 */
#ifndef EAGLE_QUANT_BATCH_MATMUL_SWIGLU_BASIC_TILING_H
#define EAGLE_QUANT_BATCH_MATMUL_SWIGLU_BASIC_TILING_H
#include "eagle_quant_batch_matmul_swiglu_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

struct BasicTiling {
    uint64_t usedCoreNum = 1;
    uint64_t singleCoreK = 1;
    uint64_t baseM = 1;
    uint64_t baseN = 1;
    uint64_t baseK = 1;
    uint64_t stepKa = 1;
    uint64_t stepKb = 1;
    uint64_t depthA1 = 1;
    uint64_t depthB1 = 1;
    uint64_t stepM = 1;
    uint64_t stepN = 1;
    uint64_t iterateOrder = 0;
    uint64_t dbL0c = 1;
    uint64_t isMclash = 0;
    uint64_t isNclash = 0;
    uint64_t mTileCntl2 = 0;
    uint64_t nTileCntl2 = 0;
    uint64_t mTileBlock = 0;
    uint64_t nTileBlock = 0;
    uint64_t calOrder = 0;
    uint64_t nPairSize = 0; // 非0时，按相隔nPairSize列的两个基本块分配任务
};

enum class BasicTilingMode : uint32_t { BASIC_TILING_MODE = 0, L2_CACHE_TILING_MODE = 1 };

class EagleQuantBatchMatmulSwigluBasicTiling : public EagleQuantBatchMatmulSwigluTiling {
  public:
    explicit EagleQuantBatchMatmulSwigluBasicTiling(gert::TilingContext *contextIn)
        : EagleQuantBatchMatmulSwigluTiling(contextIn), context(contextIn) {}
    EagleQuantBatchMatmulSwigluBasicTiling(gert::TilingContext *contextIn, EagleQuantBatchMatmulSwigluTilingData *out)
        : EagleQuantBatchMatmulSwigluTiling(contextIn, out), context(contextIn) {}
    ~EagleQuantBatchMatmulSwigluBasicTiling() override = default;

    BasicTiling basicTiling_;
    EagleQuantBatchMatmulSwigluTrans trans_ = EagleQuantBatchMatmulSwigluTrans::NO_TRANS;

  protected:
    bool IsCapable() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData，mc2使用的直接接口
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;

    bool GetUbDequantExtreSpace() override;
    ge::graphStatus CalcUbTiling() override;

    void PrintBasicTiling() const;
    int64_t PrintBasicTilingImpl() const;
    // // basic tiling
    bool CheckIfUseBasicInMix(uint64_t m, uint64_t n, uint64_t k) const;
    bool CheckNotFullLoadForMutliIterate(uint64_t m, uint64_t n, uint64_t k) const;
    void GetSocVersion();
    bool IsPertokenBasicSwitchCondition() const;
    bool CheckInBasicBenefitsRange(uint64_t m, uint64_t n, uint64_t k) const;
    bool CheckMNSmallShape(uint64_t m, uint64_t n) const;
    virtual bool CheckUseBasicTiling();
    bool IsPairedScheduleCase() const;
    bool UsePairedUbTiling() const;
    bool DoBasicTiling();
    bool CalcL0Tiling();
    bool CalcL1Tiling();
    void DoL2CacheTiling();
    void SetMatmulTilingFromBasicTiling();
    void CalcUbBasicTiling();
    void CalcBasicTilingWorkspaceSize();
    std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> CalcCoreDistribution(uint64_t mCnt, uint64_t nCnt,
        uint64_t calcOrder, uint64_t round,
        uint64_t usedCoreNum) const; // 计算核的排布
    bool SetBase(const std::vector<uint64_t> &mBases, const std::vector<uint64_t> &nBases);
    void CompareBase(std::vector<uint64_t> &basicMetrics, uint64_t baseM, uint64_t baseN);
    bool CheckCalcAndMemRatio(uint64_t baseM, uint64_t baseN) const;
    bool CheckL2Load(std::vector<uint64_t> &basicMetrics, uint64_t coreClash, uint64_t firstL2Load) const;
    bool CheckMTE1(uint64_t baseM, uint64_t baseN) const;
    bool CheckBiasAndScale(uint64_t baseN, uint64_t dbL0c = 1) const;
    uint64_t GetMaxBaseN() const;
    bool CheckDbL0c() const;
    bool GetBaseK(uint64_t baseM, uint64_t baseN);
    void CalcClashAndFirstL2Load(
        uint64_t &coreClash, uint64_t &firstL2Load, uint64_t mCnt, uint64_t nCnt, uint64_t round) const;
    void InitBasicMetrics(std::vector<uint64_t> &basicMetrics);
    bool IsMNSmallForMultiCores(uint64_t coreNum) const;
    void ProcessMNSmallShape(uint64_t baseM, uint64_t baseN, uint64_t coreNum);
    bool IsNetBNZTrans() const;
    bool IsNetBNZDecode() const;
    bool CanProcessNetDecode() const;
    void ModifyNZBase(uint64_t &baseN, uint64_t coreNum) const;
    bool ProcessBNZDecode();
    int8_t CheckLoadAndCalcSize(
        uint64_t baseM, uint64_t baseN, uint64_t bestRound, uint64_t round, uint64_t &bestLoadSize) const;
    bool CheckTrans(bool isCheckTrans, bool isSmallerLoadSize, uint64_t base = 256) const; // 256: ND2NZ aligned
    void Int4LowerAxisAlign(uint64_t &baseM, uint64_t &baseN) const;
    void ModifyBase(uint64_t &baseM, uint64_t &baseN) const;
    bool GetStepK(uint64_t &stepKa, uint64_t &stepKb) const;
    void ModifyStepKForKOuter(uint64_t &stepKa, uint64_t &stepKb) const;
    void CorrectStepK(uint64_t &bigStepK, uint64_t &smallStepK, uint64_t minStepK) const;
    uint64_t CalcL1SizeForBiasAndScale();
    uint64_t GetTotalCnt(uint64_t baseM, uint64_t baseN) const;
    bool IsTilingDataInvalid() const;
    void ResetBase(const uint64_t l0CSize);
    uint64_t GetTotalSize(uint64_t m, uint64_t k, uint64_t n) const;
    void CalcTileCnt(uint64_t outOriShape, uint64_t innerOriShape, uint64_t outBase, uint64_t innerBase,
        std::vector<std::tuple<uint64_t, uint64_t>> &tileCnt) const;
    bool IsTileClash(uint64_t outSplit, uint64_t innerSplit, std::tuple<uint64_t, uint64_t> &tileClash,
        const std::tuple<uint64_t, uint64_t, uint64_t> &params) const;
    uint64_t GetCalcOrder(uint64_t mCnt, uint64_t nCnt, uint64_t mSize, uint64_t nSize, uint64_t usedCoreNum) const;
    bool CheckTileTail(uint64_t outTail, uint64_t innerTail, uint64_t outL2SplitTmp, uint64_t innerL2SplitTmp) const;
    bool CheckTileClash(const std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> &tileInfo,
        const std::tuple<uint64_t, uint64_t, uint64_t> &params,
        std::vector<std::tuple<uint64_t, uint64_t>> &tileClash) const;
    uint64_t CalcTile(uint64_t &outTile, uint64_t &innerTile, uint64_t &outL2Split, uint64_t &innerL2Split,
        const std::tuple<uint64_t, uint64_t, double> &params) const;
    void DivisibleCoreLayout(uint64_t mCnt, uint64_t nCnt, uint64_t &calcOrder, uint64_t round) const;
    void DetermineCalcOrder();
    void SetCalcOrderinMNClashCase(uint64_t mTotalCnt, uint64_t nTotalCnt);
    bool CapBaseNForATransWeightNz();

  private:
    gert::TilingContext *context;
    platform_ascendc::SocVersion socVersion;
    mutable bool isAicAiv1_2 = false;
};

} // namespace optiling
#endif // EAGLE_QUANT_BATCH_MATMUL_SWIGLU_BASIC_TILING_H

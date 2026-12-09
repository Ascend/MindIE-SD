/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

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
 * \file vf_init_nd2nz_indexes_duplicate_mxfp4.h
 * \brief
 */

#ifndef VF_INIT_ND2NZ_INDEXES_DUPLICATE_MXFP4_H_
#define VF_INIT_ND2NZ_INDEXES_DUPLICATE_MXFP4_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
namespace NpuArch::Epilogue::Block::Mxfp4VF {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace MicroAPI;

template <typename T>
__simd_vf__ void inline init_indexs_and_duplicate_vf(__ubuf__ uint8_t *index_nd2xz, __ubuf__ T *dup_dest) {
    // Index
    RegTensor<uint8_t> index_reg, index_reg_1, index_reg_2;
    MaskReg mask_32 = CreateMask<int8_t, MaskPattern::VL32>();

    Arange((RegTensor<int8_t> &)index_reg, 0);

    ShiftLefts(index_reg, index_reg, NUM_2, mask_32);
    for (uint16_t i = 0; i < 4; ++i) {
        Adds(index_reg_1, index_reg, i, mask_32);
        Adds(index_reg_2, index_reg_1, NUM_128, mask_32);
        StoreAlign(index_nd2xz + indexSubLength * i, (RegTensor<uint8_t> &)index_reg_1, mask_32);
        StoreAlign(index_nd2xz + indexSubLength * i + NUM_128, (RegTensor<uint8_t> &)index_reg_2, mask_32);
    }

    // Duplicate
    RegTensor<T> src;
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    Duplicate(src, MIN_VALUE);
    for (uint16_t i = 0; i < 4; ++i) {
        StoreAlign<T, MicroAPI::StoreDist::DIST_NORM_B16>(dup_dest + i * 128, src, preg_all_16bit);
    }
}

template <typename T>
__aicore__ inline void InitIndexesAndDuplicateCallVF(
    LocalTensor<uint8_t> &nd2nzIndexes, const LocalTensor<T> &localGlobalMaxUB) {
    __ubuf__ uint8_t *index_nd2xz = (__ubuf__ uint8_t *)nd2nzIndexes.GetPhyAddr();

    __ubuf__ T *local_global_max_buf = (__ubuf__ T *)localGlobalMaxUB.GetPhyAddr();

    init_indexs_and_duplicate_vf<T>(index_nd2xz, local_global_max_buf);
}

} // namespace NpuArch::Epilogue::Block::Mxfp4VF
#endif // VF_INIT_ND2NZ_INDEXES_DUPLICATE_MXFP4_H_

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

#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "eagle_split_norm_rope_concat_ascend950.h"
#else
#include "eagle_split_norm_rope_concat_head128.h"
#endif

using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <typename T, bool normOutFp32, uint32_t groupSize = 1>
using EagleSplitNormRopeConcatKernel =
    eagle_snrc::EagleSplitNormRopeConcatAscend950<T, normOutFp32, groupSize == 1 ? 128 : 64>;
#else
template <typename T, bool normOutFp32, uint32_t groupSize = 1>
using EagleSplitNormRopeConcatKernel = eagle_snrc::EagleSplitNormRopeConcatHead128<T, normOutFp32, groupSize>;
#endif

template <typename T, bool normOutFp32, uint32_t groupSize = 1>
__aicore__ inline void RunEagle(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query,
    GM_ADDR key, GM_ADDR value, const EagleSplitNormRopeConcatTilingData &data) {
    EagleSplitNormRopeConcatKernel<T, normOutFp32, groupSize> op;
    op.Init(qkv, qw, kw, cos, sin, query, key, value, data);
    op.Process();
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <typename T, bool normOutFp32, uint32_t dim>
__aicore__ inline void RunPartitioned(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query,
    GM_ADDR key, GM_ADDR value, GM_ADDR tiling) {
    GET_TILING_DATA_WITH_STRUCT(EagleSplitNormRopeConcatPartitionedTilingData, data, tiling);
    eagle_snrc::EagleSplitNormRopeConcatAscend950<T, normOutFp32, dim, EagleSplitNormRopeConcatPartitionedTilingData>
        op;
    op.Init(qkv, qw, kw, cos, sin, query, key, value, data);
    op.Process();
}
#endif

extern "C" __global__ __aicore__ void eagle_split_norm_rope_concat(GM_ADDR qkv, GM_ADDR head_counts,
    GM_ADDR norm_query_weight, GM_ADDR norm_key_weight, GM_ADDR rope_cos, GM_ADDR rope_sin, GM_ADDR query, GM_ADDR key,
    GM_ADDR value, GM_ADDR workspace, GM_ADDR tiling) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (TILING_KEY_IS(211)) {
        RunPartitioned<half, true, 128>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(212)) {
        RunPartitioned<bfloat16_t, true, 128>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(221)) {
        RunPartitioned<half, false, 128>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(222)) {
        RunPartitioned<bfloat16_t, false, 128>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(311)) {
        RunPartitioned<half, true, 64>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(312)) {
        RunPartitioned<bfloat16_t, true, 64>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(321)) {
        RunPartitioned<half, false, 64>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
    if (TILING_KEY_IS(322)) {
        RunPartitioned<bfloat16_t, false, 64>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, tiling);
        return;
    }
#endif
    GET_TILING_DATA_WITH_STRUCT(EagleSplitNormRopeConcatTilingData, data, tiling);
    // head_counts is value-dependent host metadata; its values are carried in tiling.
    if (TILING_KEY_IS(11)) {
        RunEagle<half, true>(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(12)) {
        RunEagle<bfloat16_t, true>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(21)) {
        RunEagle<half, false>(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(22)) {
        RunEagle<bfloat16_t, false>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(111)) {
        RunEagle<half, true, 2>(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(112)) {
        RunEagle<bfloat16_t, true, 2>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(121)) {
        RunEagle<half, false, 2>(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    } else if (TILING_KEY_IS(122)) {
        RunEagle<bfloat16_t, false, 2>(
            qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, data);
    }
}

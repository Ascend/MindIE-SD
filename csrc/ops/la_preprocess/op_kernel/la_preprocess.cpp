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
#include "la_preprocess.h"

template <typename T, int32_t HEAD_DIM, typename QK_DST = half>
static __aicore__ inline void RunLaPreprocess(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR out_query,
    GM_ADDR out_key, GM_ADDR out_value, const LaPreprocessTilingData &tiling) {
    mmdit_ops::kernels::LaPreprocess<T, half, HEAD_DIM, 1, QK_DST> op;
    AscendC::TPipe pipe;
    op.Init(query, key, value, out_query, out_key, out_value, &tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void la_preprocess(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR out_query,
    GM_ADDR out_key, GM_ADDR out_value, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(0)) {
        RunLaPreprocess<bfloat16_t, 128>(query, key, value, out_query, out_key, out_value, tiling_data);
    } else if (TILING_KEY_IS(1)) {
        RunLaPreprocess<half, 128>(query, key, value, out_query, out_key, out_value, tiling_data);
    } else if (TILING_KEY_IS(2)) {
        RunLaPreprocess<bfloat16_t, 256>(query, key, value, out_query, out_key, out_value, tiling_data);
    } else if (TILING_KEY_IS(3)) {
        RunLaPreprocess<half, 256>(query, key, value, out_query, out_key, out_value, tiling_data);
    } else if (TILING_KEY_IS(4)) {
        RunLaPreprocess<bfloat16_t, 128, bfloat16_t>(query, key, value, out_query, out_key, out_value, tiling_data);
    } else if (TILING_KEY_IS(5)) {
        RunLaPreprocess<bfloat16_t, 256, bfloat16_t>(query, key, value, out_query, out_key, out_value, tiling_data);
    }
}

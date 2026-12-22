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
#include "eagle_split_norm_rope_concat_ascend950.h"

using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <bool fp32, uint32_t dim, uint32_t qBits, uint32_t kBits, uint32_t vBits>
__aicore__ inline void RunConcatMxQuant(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR q,
    GM_ADDR k, GM_ADDR v, GM_ADDR qs, GM_ADDR ks, GM_ADDR vs, const EagleSplitNormRopeConcatTilingData &data) {
    eagle_snrc::EagleSplitNormRopeConcatAscend950<bfloat16_t, fp32, dim, EagleSplitNormRopeConcatTilingData, qBits,
        kBits, vBits>
        op;
    constexpr bool useFp8 = qBits == 8 || kBits == 8 || vBits == 8;
    constexpr uint16_t overflowBit = 60;
    uint64_t savedOverflowMode = 0;
    if constexpr (useFp8) {
        // On Ascend 950, CTRL[60] must be zero for SatMode::SAT to saturate E4M3FN casts.
        savedOverflowMode = AscendC::GetCtrlSpr<overflowBit, overflowBit>();
        AscendC::SetCtrlSpr<overflowBit, overflowBit>(0);
    }
    op.Init(qkv, qw, kw, cos, sin, q, k, v, data, qs, ks, vs);
    op.Process();
    if constexpr (useFp8) {
        AscendC::SetCtrlSpr<overflowBit, overflowBit>(savedOverflowMode);
    }
}
#endif

extern "C" __global__ __aicore__ void eagle_split_norm_rope_concat_mx_quant(GM_ADDR qkv, GM_ADDR head_counts,
    GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR qs, GM_ADDR ks,
    GM_ADDR vs, GM_ADDR workspace, GM_ADDR tiling) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    GET_TILING_DATA(data, tiling);
    if (TILING_KEY_IS(12)) {
        RunConcatMxQuant<true, 128, 0, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(22)) {
        RunConcatMxQuant<false, 128, 0, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(112)) {
        RunConcatMxQuant<true, 64, 0, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(122)) {
        RunConcatMxQuant<false, 64, 0, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(1012)) {
        RunConcatMxQuant<true, 128, 4, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(1022)) {
        RunConcatMxQuant<false, 128, 4, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(1112)) {
        RunConcatMxQuant<true, 64, 4, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(1122)) {
        RunConcatMxQuant<false, 64, 4, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(2012)) {
        RunConcatMxQuant<true, 128, 0, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(2022)) {
        RunConcatMxQuant<false, 128, 0, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(2112)) {
        RunConcatMxQuant<true, 64, 0, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(2122)) {
        RunConcatMxQuant<false, 64, 0, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(3012)) {
        RunConcatMxQuant<true, 128, 4, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(3022)) {
        RunConcatMxQuant<false, 128, 4, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(3112)) {
        RunConcatMxQuant<true, 64, 4, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(3122)) {
        RunConcatMxQuant<false, 64, 4, 4, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(4012)) {
        RunConcatMxQuant<true, 128, 0, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(4022)) {
        RunConcatMxQuant<false, 128, 0, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(4112)) {
        RunConcatMxQuant<true, 64, 0, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(4122)) {
        RunConcatMxQuant<false, 64, 0, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(5012)) {
        RunConcatMxQuant<true, 128, 4, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(5022)) {
        RunConcatMxQuant<false, 128, 4, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(5112)) {
        RunConcatMxQuant<true, 64, 4, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(5122)) {
        RunConcatMxQuant<false, 64, 4, 0, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(6012)) {
        RunConcatMxQuant<true, 128, 0, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(6022)) {
        RunConcatMxQuant<false, 128, 0, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(6112)) {
        RunConcatMxQuant<true, 64, 0, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(6122)) {
        RunConcatMxQuant<false, 64, 0, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(7012)) {
        RunConcatMxQuant<true, 128, 4, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(7022)) {
        RunConcatMxQuant<false, 128, 4, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(7112)) {
        RunConcatMxQuant<true, 64, 4, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(7122)) {
        RunConcatMxQuant<false, 64, 4, 4, 4>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(9012)) {
        RunConcatMxQuant<true, 128, 8, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(9022)) {
        RunConcatMxQuant<false, 128, 8, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(9112)) {
        RunConcatMxQuant<true, 64, 8, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(9122)) {
        RunConcatMxQuant<false, 64, 8, 0, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(10012)) {
        RunConcatMxQuant<true, 128, 0, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(10022)) {
        RunConcatMxQuant<false, 128, 0, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(10112)) {
        RunConcatMxQuant<true, 64, 0, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(10122)) {
        RunConcatMxQuant<false, 64, 0, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(11012)) {
        RunConcatMxQuant<true, 128, 8, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(11022)) {
        RunConcatMxQuant<false, 128, 8, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(11112)) {
        RunConcatMxQuant<true, 64, 8, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(11122)) {
        RunConcatMxQuant<false, 64, 8, 8, 0>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(12012)) {
        RunConcatMxQuant<true, 128, 0, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(12022)) {
        RunConcatMxQuant<false, 128, 0, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(12112)) {
        RunConcatMxQuant<true, 64, 0, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(12122)) {
        RunConcatMxQuant<false, 64, 0, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(13012)) {
        RunConcatMxQuant<true, 128, 8, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(13022)) {
        RunConcatMxQuant<false, 128, 8, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(13112)) {
        RunConcatMxQuant<true, 64, 8, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(13122)) {
        RunConcatMxQuant<false, 64, 8, 0, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(14012)) {
        RunConcatMxQuant<true, 128, 0, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(14022)) {
        RunConcatMxQuant<false, 128, 0, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(14112)) {
        RunConcatMxQuant<true, 64, 0, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(14122)) {
        RunConcatMxQuant<false, 64, 0, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(15012)) {
        RunConcatMxQuant<true, 128, 8, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(15022)) {
        RunConcatMxQuant<false, 128, 8, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(15112)) {
        RunConcatMxQuant<true, 64, 8, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    } else if (TILING_KEY_IS(15122)) {
        RunConcatMxQuant<false, 64, 8, 8, 8>(qkv, qw, kw, cos, sin, query, key, value, qs, ks, vs, data);
    }
#endif
}

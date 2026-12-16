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

#ifndef EQBSA_PACKED_V_SCALE_H
#define EQBSA_PACKED_V_SCALE_H

#include "eff_rows_tile.h"

namespace BsaKernelArch35 {

// Each GM row holds [D, 2] finite E8M0 bytes, including the unused half of a tail pair.
struct PackedVScaleRuns {
    struct Span {
        uint32_t srcPair;
        uint16_t dstPair;
        uint16_t pairs;
    };
    struct Run : Span {
        uint16_t srcDValue; // ND2NZ source pitch in 16-bit elements.
    };
    Span runs[PackedKvTile::MAX_PAIRS];
    uint32_t count = 0;

    // Return true when this prefix extends the last contiguous scale burst.
    __aicore__ inline bool Append(uint32_t srcPair, uint32_t dstPair, uint32_t pairs) {
        if (count != 0) {
            auto &last = runs[count - 1];
            if (last.srcPair + last.pairs == srcPair) {
                last.pairs += pairs;
                return true;
            }
        }
        runs[count++] = {srcPair, static_cast<uint16_t>(dstPair), static_cast<uint16_t>(pairs)};
        return false;
    }

    // Preserve contiguous bursts first. Several otherwise isolated rows can
    // share a strided ND2NZ if their GM pitch fits the instruction.
    __aicore__ inline Run Next(uint32_t &i, uint16_t pairPitch) const {
        Run r{runs[i++], pairPitch};
        if (r.pairs != 1 || i == count || runs[i].pairs != 1 || runs[i].srcPair <= r.srcPair) {
            return r;
        }
        uint32_t step = runs[i].srcPair - r.srcPair;
        const uint64_t srcPitch = static_cast<uint64_t>(step) * pairPitch;
        if (srcPitch > UINT16_MAX) {
            return r;
        }
        r.srcDValue = static_cast<uint16_t>(srcPitch);
        do {
            ++r.pairs;
            ++i;
        } while (i < count && runs[i].pairs == 1 && runs[i].srcPair > runs[i - 1].srcPair &&
            runs[i].srcPair - runs[i - 1].srcPair == step);
        return r;
    }
};

// AIC-only metadata lives in the same ring slot as the K/V segments.
struct PackedMxKvTile : PackedKvTile {
    PackedVScaleRuns vScales;

    __aicore__ inline void Reset() {
        PackedKvTile::Reset();
        vScales.count = 0;
    }

    __aicore__ inline void Append(EffRowsTile prefix, uint32_t pairs) {
        if (vScales.Append(prefix.start / PAIR_ROWS, packedWidth / PAIR_ROWS, pairs)) {
            // The pairs adjoin in GM and L1. Only a partial last pair separates the valid rows.
            auto &prev = segments[segmentCount - 1];
            if (prev.validRows % PAIR_ROWS == 0) {
                prev.validRows += prefix.length;
                return;
            }
        }
        PackedKvTile::Append(prefix, pairs);
    }
};
}
#endif

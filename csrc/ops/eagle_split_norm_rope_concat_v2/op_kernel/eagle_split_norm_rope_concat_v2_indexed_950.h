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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_INDEXED_950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_INDEXED_950_H
#include "eagle_split_norm_rope_concat_v2_config_950.h"
#include "eagle_split_norm_rope_concat_v2_dma_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc_v2 {
using namespace AscendC;

template <bool indexed> class IndexedRows950 {};

template <> class IndexedRows950<true> {
  public:
    __aicore__ inline uint32_t Init(GM_ADDR tokens, GM_ADDR groups, uint32_t groupCount, uint32_t tokenBytes,
        uint32_t groupBytes, uint32_t phaseBytes, const EagleSplitNormRopeConcatV2CommonTilingData &data) {
        tokens_.SetGlobalBuffer(tokens);
        tokenBytes_ = tokenBytes;
        groupBytes_ = groupBytes;
        groups_ = groupCount;
        if (groups_ == 3) {
            modes_.SetGlobalBuffer(groups);
        }
        seq_ = data.seq;
        tile_ = data.tokenTileQ;
        // The two aligned index arrays follow the VF guard in each phase queue slot.
        phaseBytes_ = phaseBytes;
        indexBytes_ = (data.ropeCacheTokens * sizeof(int64_t) + 31) / 32 * 32;
        return phaseBytes + 2 * indexBytes_;
    }

    template <typename Phase>
    __aicore__ inline void Prefetch(const LocalTensor<Phase> &cache, int64_t begin, uint16_t count) {
        auto tokens = cache.template ReinterpretCast<uint8_t>()[phaseBytes_];
        dma950::Load(tokens, tokens_[begin * tokenBytes_], 1, count * tokenBytes_, 0, 0);
        if (groups_ == 3) {
            dma950::Load(tokens[indexBytes_], modes_[begin * groupBytes_], 1, count * groupBytes_, 0, 0);
        }
    }

    __aicore__ inline void WaitReady(TPipe &pipe) {
        // VECIN orders vector reads. The scalar index reads need their own hand-off.
        const auto ready = pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(ready);
        WaitFlag<HardEvent::MTE2_S>(ready);
    }

    template <typename Phase> __aicore__ inline void Begin(const LocalTensor<Phase> &cache, int64_t begin) {
        begin_ = begin;
        sources_ = cache.template ReinterpretCast<uint8_t>()[phaseBytes_];
        groupIds_ = sources_[indexBytes_];
    }

    __aicore__ inline void End(TPipe &pipe) {
        const auto done = pipe.FetchEventID(HardEvent::S_MTE2);
        SetFlag<HardEvent::S_MTE2>(done);
        WaitFlag<HardEvent::S_MTE2>(done);
    }

    __aicore__ inline uint32_t Weight(int64_t token, bool key) {
        uint32_t group = 0;
        if (groups_ == 3) {
            group = ReadIndex(groupIds_, groupBytes_, token - begin_, groups_);
        }
        return (key ? groups_ : 0) + group;
    }

    template <typename T>
    __aicore__ inline void Load(
        const LocalTensor<T> &dst, const GlobalTensor<T> &packed, int64_t token, uint16_t count, uint32_t component) {
        constexpr uint32_t elements = INDEXED_HEADS_950 * 128;
        constexpr uint32_t bytes = elements * sizeof(T);
        const uint32_t offset = token - begin_;
        // Q of the next tile may already be in flight when V of the current tile is loaded.
        auto &runs = runs_[(offset / tile_) % 2];
        if (component == 0) {
            runs.size = 0;
            for (uint16_t i = 0; i < count; ++i) {
                const uint32_t src = ReadIndex(sources_, tokenBytes_, offset + i, seq_);
                if (i == 0 || src != runs.start[runs.size - 1] + runs.length[runs.size - 1]) {
                    runs.start[runs.size] = src;
                    runs.length[runs.size] = 0;
                    ++runs.size;
                }
                ++runs.length[runs.size - 1];
            }
        }
        uint32_t output = 0;
        for (uint16_t i = 0; i < runs.size; ++i) {
            const int64_t base = (static_cast<int64_t>(runs.start[i]) * 3 + component) * elements;
            dma950::Load(dst[output], packed[base], runs.length[i], bytes, 2 * bytes, 0);
            output += runs.length[i] * elements;
        }
    }

  private:
    // Check before narrowing even when the caller has disabled host validation.
    __aicore__ inline uint32_t ReadIndex(const LocalTensor<uint8_t> &ids, uint32_t bytes, uint32_t row, int64_t limit) {
        const int64_t index =
            bytes == 8 ? ids.ReinterpretCast<int64_t>().GetValue(row) : ids.ReinterpretCast<int32_t>().GetValue(row);
        return index >= 0 && index < limit ? static_cast<uint32_t>(index) : 0;
    }

    struct Runs {
        uint32_t start[INDEXED_TILE_950];
        uint16_t length[INDEXED_TILE_950];
        uint16_t size;
    };
    Runs runs_[2];
    GlobalTensor<uint8_t> tokens_, modes_;
    LocalTensor<uint8_t> sources_, groupIds_;
    int64_t begin_, seq_;
    uint32_t groups_, tile_, phaseBytes_, indexBytes_, tokenBytes_, groupBytes_;
};
} // namespace eagle_snrc_v2
#endif
#endif

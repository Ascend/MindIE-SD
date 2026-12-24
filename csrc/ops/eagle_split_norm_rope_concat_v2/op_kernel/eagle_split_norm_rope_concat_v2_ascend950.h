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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_ASCEND950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_ASCEND950_H
#include "eagle_split_norm_rope_concat_v2_config_950.h"
#include "eagle_split_norm_rope_concat_v2_vector_950.h"
#include "eagle_split_norm_rope_concat_v2_dma_950.h"
#include "eagle_split_norm_rope_concat_v2_indexed_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc_v2 {
using namespace AscendC;

// Each core owns a contiguous token interval, split at batch boundaries.
// Q/K advance independently inside each shared coefficient window; V has its
// own tile and may advance beyond that window without consuming coefficients.
template <typename T, NormMode normMode, uint32_t DIM, bool groupedHalf = false, bool ropeFused = false,
    typename Weight = T>
class EagleSplitNormRopeConcatV2Ascend950 {
  public:
    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query,
        GM_ADDR key, GM_ADDR value, GM_ADDR kCache, const EagleSplitNormRopeConcatV2CommonTilingData &tiling,
        const uint32_t *sections = nullptr, uint32_t sectionCount = 0, GM_ADDR tokens = nullptr,
        GM_ADDR groups = nullptr, uint32_t weightGroups = 1, uint32_t tokenBytes = 0, uint32_t groupBytes = 0) {
        data_ = tiling;
        totalHeads_ = data_.qHeads + data_.kHeads + data_.vHeads;
        packed_.SetGlobalBuffer((__gm__ T *)qkv);
        qw_.SetGlobalBuffer((__gm__ Weight *)qw);
        kw_.SetGlobalBuffer((__gm__ Weight *)kw);
        cos_.SetGlobalBuffer((__gm__ RopeT *)cos);
        sin_.SetGlobalBuffer((__gm__ RopeT *)sin);
        query_.SetGlobalBuffer((__gm__ T *)query);
        key_.SetGlobalBuffer((__gm__ T *)key);
        value_.SetGlobalBuffer((__gm__ T *)value);
        if constexpr (PRO_CACHE) {
            if (data_.kCacheMode != 0) {
                kCache_.SetGlobalBuffer((__gm__ T *)kCache);
            }
        }
        const uint32_t qRows = data_.tokenTileQ * data_.qHeads;
        const uint32_t kRows = data_.tokenTileK * data_.kHeads;
        const uint32_t normBytes = (qRows > kRows ? qRows : kRows) * ROW_BYTES;
        pipe_.InitBuffer(input_, 2, normBytes);
        for (uint32_t slot = 0; slot < OUTPUT_SLOTS_950; ++slot) {
            pipe_.InitBuffer(output_[slot], 1, normBytes);
        }
        pipe_.InitBuffer(valueQueue_, 1, data_.tokenTileV * data_.vHeads * ROW_BYTES);
        const uint32_t weightSize = INDEXED ? weightGroups * DIM : DIM;
        pipe_.InitBuffer(weightQueue_, 1, 2 * weightSize * sizeof(Weight));
        pipe_.InitBuffer(maps_, 3 * DIM * sizeof(uint32_t));
        // Match the final full-row VF load accounted for in Plan950Cache.
        const uint32_t guardBytes = ((DIM - CacheStride()) * sizeof(RopeT) + 31) / 32 * 32;
        uint32_t cacheBytes = 2 * data_.ropeCacheTokens * CacheStride() * sizeof(RopeT) + guardBytes;
        if constexpr (INDEXED) {
            cacheBytes = indexed_.Init(tokens, groups, weightGroups, tokenBytes, groupBytes, cacheBytes, data_);
        }
        for (uint32_t slot = 0; slot < data_.ropeCacheSlots; ++slot) {
            pipe_.InitBuffer(ropeQueue_[slot], 1, cacheBytes);
        }
        outputSlot_ = 0;
        PrepareMaps(sections, sectionCount);
        const auto event = pipe_.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        if (data_.normType == 3) {
            weights_ = weightQueue_.AllocTensor<Weight>();
            DataCopy(weights_, qw_, weightSize);
            DataCopy(weights_[weightSize], kw_, weightSize);
            weightQueue_.EnQue(weights_);
            weights_ = weightQueue_.DeQue<Weight>();
        }
    }

    __aicore__ inline void Process() {
        const int64_t total = data_.batch * data_.seq;
        int64_t begin = total * GetBlockIdx() / GetBlockNum();
        const int64_t end = total * (GetBlockIdx() + 1) / GetBlockNum();
        while (begin < end) {
            const int64_t batchEnd = (begin / data_.seq + 1) * data_.seq;
            const int64_t stop = batchEnd < end ? batchEnd : end;
            ProcessBatch(begin, stop);
            begin = stop;
        }
        if (data_.normType == 3) {
            weightQueue_.FreeTensor(weights_);
        }
    }

  private:
    __aicore__ inline uint32_t CacheStride() { return DIM == 64 ? DIM : data_.ropeWidth; }
    static constexpr uint32_t ROW_BYTES = DIM * sizeof(T);
    static constexpr bool INDEXED = IsSameType<Weight, float>::value;
    static constexpr bool PRO_CACHE = DIM == 128 && normMode == NormMode::Bf16Gain && sizeof(RopeT) == sizeof(float);
    struct Task {
        int64_t token;
        uint16_t tokens;
        bool key;
    };

    __aicore__ inline uint16_t Count(int64_t begin, int64_t end, uint32_t tile) {
        const int64_t remaining = end - begin;
        return static_cast<uint16_t>(remaining < tile ? remaining : tile);
    }

    __aicore__ inline Task TakeTask(int64_t &query, int64_t &key, bool &preferKey, int64_t end) {
        const bool useKey = key < end && (preferKey || query == end);
        auto &position = useKey ? key : query;
        Task x{position, Count(position, end, useKey ? data_.tokenTileK : data_.tokenTileQ), useKey};
        position += x.tokens;
        preferKey = !useKey;
        return x;
    }

    __aicore__ inline void CopyInRope(uint32_t slot, int64_t begin, uint16_t count) {
        auto cache = ropeQueue_[slot].AllocTensor<RopeT>(); // Vector -> MTE2 on slot reuse.
        const int64_t first = data_.ropeBatch == 1 ? begin % data_.seq : begin;
        const uint32_t widthBytes = data_.ropeWidth * sizeof(RopeT);
        // Keep the multi-segment DMA API: one submission per coefficient table,
        // packed GM rows and continuous cos/sin UB regions, both gaps zero.
        const uint32_t gap = CacheStride() * sizeof(RopeT) / 32 - (widthBytes + 31) / 32;
        dma950::Load(cache, cos_[first * data_.ropeWidth], count, widthBytes, 0, gap);
        dma950::Load(
            cache[data_.ropeCacheTokens * CacheStride()], sin_[first * data_.ropeWidth], count, widthBytes, 0, gap);
        if constexpr (INDEXED) {
            indexed_.Prefetch(cache, begin, count);
        }
        ropeQueue_[slot].EnQue(cache);
    }

    __aicore__ inline void ProcessBatch(int64_t begin, int64_t end) {
        uint32_t slot = 0;
        int64_t valuePosition = begin;
        CopyInRope(slot, begin, Count(begin, end, data_.ropeCacheTokens));
        while (begin < end) {
            const int64_t windowEnd = begin + Count(begin, end, data_.ropeCacheTokens);
            const uint32_t nextSlot = (slot + 1) % ROPE_CACHE_SLOTS_950;
            if constexpr (INDEXED) {
                indexed_.WaitReady(pipe_);
            }
            // A second window is possible only when the Host allocated both slots.
            if (windowEnd < end) {
                CopyInRope(nextSlot, windowEnd, Count(windowEnd, end, data_.ropeCacheTokens));
            }
            auto cache = ropeQueue_[slot].DeQue<RopeT>(); // MTE2 -> Vector for this window.
            if constexpr (INDEXED) {
                indexed_.Begin(cache, begin);
            }
            ProcessWindow(begin, windowEnd, INDEXED ? windowEnd : end, valuePosition, cache);
            if constexpr (INDEXED) {
                indexed_.End(pipe_);
            }
            // Both Q and K cursors reached windowEnd; Free/Alloc also protects
            // their outstanding VF reads before a later MTE2 refill.
            ropeQueue_[slot].FreeTensor(cache);
            begin = windowEnd;
            slot = nextSlot;
        }
    }

    __aicore__ inline void ProcessWindow(
        int64_t begin, int64_t end, int64_t batchEnd, int64_t &valuePosition, const LocalTensor<RopeT> &cache) {
        int64_t query = begin, key = begin;
        bool preferKey = false;
        Task current = TakeTask(query, key, preferKey, end);
        CopyInNorm(current);
        while (current.tokens > 0) {
            const Task next = TakeTask(query, key, preferKey, end);
            if (next.tokens > 0) {
                CopyInNorm(next);
            }
            // V retains its independent tile, in-place layout transform and
            // MTE2 -> MTE3 queue. Its first load precedes this K computation.
            Task valueTask{valuePosition, 0, true};
            if (current.key && valuePosition < current.token + current.tokens) {
                valueTask.tokens = Count(valuePosition, batchEnd, data_.tokenTileV);
                CopyInValue(valueTask);
            }
            if (PRO_CACHE && current.key && data_.kCacheMode == static_cast<uint32_t>(KCacheMode::Normalized)) {
                ComputeAndStore<PRO_CACHE>(current, begin, cache);
            } else {
                ComputeAndStore<false>(current, begin, cache);
            }
            if (valueTask.tokens > 0) {
                CopyOutValue(valueTask); // K's Store has already been submitted.
                valuePosition += valueTask.tokens;
            }
            // A smaller V tile may need more than one copy for this K tile.
            while (current.key && valuePosition < current.token + current.tokens) {
                valueTask = {valuePosition, Count(valuePosition, batchEnd, data_.tokenTileV), true};
                CopyInValue(valueTask);
                CopyOutValue(valueTask);
                valuePosition += valueTask.tokens;
            }
            current = next;
        }
    }

    // The VF always consumes [tokens, heads, D]. Only V can bypass it and go straight to BNSD.
    __aicore__ inline void CopyInInterleaved(
        const LocalTensor<T> &dst, const Task &x, uint32_t component, bool headMajor) {
        const uint16_t heads = static_cast<uint16_t>(data_.qHeads);
        if (static_cast<InputLayout>(data_.inputLayout) == InputLayout::SH3D) {
            const int64_t base = (x.token * heads * 3 + component) * DIM;
            dma950::LoadComponent<T, DIM>(dst, packed_[base], x.tokens, heads, heads, headMajor);
        } else {
            const int64_t batch = x.token / data_.seq, sequence = x.token % data_.seq;
            const int64_t base = ((batch * heads * data_.seq + sequence) * 3 + component) * DIM;
            dma950::LoadComponent<T, DIM>(dst, packed_[base], heads, x.tokens, data_.seq, !headMajor);
        }
    }

    __aicore__ inline void CopyInNorm(const Task &x) {
        auto input = input_.AllocTensor<T>();
        if constexpr (INDEXED) {
            indexed_.Load(input, packed_, x.token, x.tokens, x.key ? 1 : 0);
        } else if (static_cast<InputLayout>(data_.inputLayout) == InputLayout::Packed) {
            const int64_t heads = x.key ? data_.kHeads : data_.qHeads;
            const int64_t first = x.key ? data_.qHeads : 0;
            dma950::Load(input, packed_[(x.token * totalHeads_ + first) * DIM], x.tokens, heads * ROW_BYTES,
                static_cast<uint64_t>(totalHeads_ - heads) * ROW_BYTES, 0);
        } else {
            CopyInInterleaved(input, x, x.key ? 1 : 0, false);
        }
        input_.EnQue(input);
    }

    // Half uses one section unless the host supplies multiple groups. Interleave always pairs adjacent lanes.
    __aicore__ inline void PrepareMaps(const uint32_t *sections, uint32_t sectionCount) {
        auto partner = maps_.Get<uint32_t>();
        auto cache = partner[DIM];
        auto signs = maps_.Get<float>()[2 * DIM];
        const bool compact = data_.ropeWidth != data_.rotaryDim;
        const bool interleave = data_.ropeType == 0;
        const uint32_t groups = groupedHalf ? sectionCount : 1;
        uint32_t start = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t width = groupedHalf ? sections[g] : data_.rotaryDim;
            const uint32_t halfWidth = width / 2;
            for (uint32_t i = 0; i < halfWidth; ++i) {
                const uint32_t left = start + (interleave ? 2 * i : i);
                const uint32_t right = left + (interleave ? 1 : halfWidth);
                const uint32_t phase = start / 2 + i;
                partner.SetValue(left, right);
                partner.SetValue(right, left);
                signs.SetValue(left, -1.0f);
                signs.SetValue(right, 1.0f);
                cache.SetValue(left, compact ? phase : left);
                cache.SetValue(right, compact ? phase : right);
            }
            start += width;
        }
        // Gather can touch masked lanes before selecting the unrotated tail.
        for (uint32_t d = start; d < DIM; ++d) {
            partner.SetValue(d, d);
            cache.SetValue(d, 0);
            signs.SetValue(d, 1.0f);
        }
    }

    using Span = reg950::RotarySpan;
    using Pairing = reg950::Pairing;
    struct HeadRows {
        __ubuf__ T *out;
        __ubuf__ T *in;
        __ubuf__ Weight *weight;
        __ubuf__ RopeT *cosine;
        __ubuf__ RopeT *sine;
        __ubuf__ uint32_t *map;
        __ubuf__ float *sign;
        uint16_t count;
        uint32_t stride;
        __ubuf__ T *cache;
    };

    template <Span span, Pairing pairing, bool affine, bool saveNorm, bool multiHead>
    __aicore__ inline void Compute128Vf(const HeadRows &r) {
        asc_vf_call<
            reg950::ComputeBlock128<T, span, pairing, affine, normMode, ropeFused, saveNorm, Weight, multiHead>>(r.out,
            r.in, r.weight, r.cosine, r.sine, r.map, r.map + DIM, r.sign, r.count, data_.rotaryDim, data_.ropeWidth,
            data_.eps, r.stride, r.cache);
    }

    template <Span span, Pairing pairing, bool affine, bool saveNorm = false>
    __aicore__ inline void Compute128(const HeadRows &r) {
        if constexpr (INDEXED) {
            Compute128Vf<span, pairing, affine, saveNorm, true>(r);
        } else {
            // One FP32 lane per head. All complete groups use the same vector function.
            HeadRows part = r;
            uint32_t remaining = r.count;
            while (remaining >= reg950::HEAD_GROUP) {
                const uint32_t active =
                    remaining < reg950::LANES ? remaining - remaining % reg950::HEAD_GROUP : reg950::LANES;
                part.count = static_cast<uint16_t>(active);
                Compute128Vf<span, pairing, affine, saveNorm, true>(part);
                remaining -= active;
                if (remaining > 0) {
                    // Input heads are contiguous, BNSD output heads are strided.
                    part.in += active * DIM;
                    part.out += active * r.stride;
                    part.cache += active * r.stride;
                }
            }
            if (remaining > 0) {
                part.count = static_cast<uint16_t>(remaining);
                Compute128Vf<span, pairing, affine, saveNorm, false>(part);
            }
        }
    }

    template <Span span, bool affine> __aicore__ inline void ComputeSpan(const HeadRows &r) {
        if constexpr (groupedHalf) {
            Compute128<span, Pairing::GroupedHalf, affine>(r);
        } else if (data_.ropeType == 0) {
            Compute128<span, Pairing::Interleave, affine>(r);
        } else {
            Compute128<span, Pairing::Half, affine>(r);
        }
    }

    template <bool affine> __aicore__ inline void ComputeRows(const HeadRows &r) {
        if constexpr (DIM == 64) {
            asc_vf_call<reg950::Compute64<T, affine, normMode, ropeFused>>(r.out, r.in, r.weight, r.cosine, r.sine,
                r.map, r.map + DIM, r.sign, r.count, data_.rotaryDim, data_.eps, r.stride);
        } else if (data_.rotaryDim < reg950::LANES) {
            ComputeSpan<Span::LowPartial, affine>(r);
        } else if (data_.rotaryDim == reg950::LANES) {
            ComputeSpan<Span::LowFull, affine>(r);
        } else if (data_.rotaryDim < DIM) {
            ComputeSpan<Span::BothPartial, affine>(r);
        } else {
            ComputeSpan<Span::BothFull, affine>(r);
        }
    }

    __aicore__ inline void StoreRawKey(const Task &x, const LocalTensor<T> &input) {
        // VECIN has two readers. Its queue protects the VF; order MTE3 separately
        // after the input DMA and before MTE2 can refill this slot.
        const auto ready = pipe_.FetchEventID(HardEvent::MTE2_MTE3);
        SetFlag<HardEvent::MTE2_MTE3>(ready);
        WaitFlag<HardEvent::MTE2_MTE3>(ready);
        Store(kCache_, input, x, static_cast<uint16_t>(data_.kHeads));
        const auto done = pipe_.FetchEventID(HardEvent::MTE3_MTE2);
        SetFlag<HardEvent::MTE3_MTE2>(done);
        WaitFlag<HardEvent::MTE3_MTE2>(done);
    }

    template <bool saveNorm>
    __aicore__ inline void ComputeAndStore(const Task &x, int64_t cacheStart, const LocalTensor<RopeT> &cache) {
        auto input = input_.DeQue<T>();
        if constexpr (PRO_CACHE && !saveNorm) {
            if (x.key && data_.kCacheMode == static_cast<uint32_t>(KCacheMode::Raw)) {
                StoreRawKey(x, input);
            }
        }
        auto &queue = output_[outputSlot_];
        auto output = queue.AllocTensor<T>(); // Prior MTE3 read completes before reuse.
        // A normalized K consumes two of the existing three output slots. Both are SND.
        const uint32_t next = (outputSlot_ + 1) % OUTPUT_SLOTS_950;
        LocalTensor<T> normalized;
        if constexpr (saveNorm) {
            normalized = output_[next].AllocTensor<T>();
        }
        auto *in = (__ubuf__ T *)input.GetPhyAddr();
        auto *out = (__ubuf__ T *)output.GetPhyAddr();
        auto *map = (__ubuf__ uint32_t *)maps_.Get<uint32_t>().GetPhyAddr();
        auto *sign = (__ubuf__ float *)(map + 2 * DIM);
        const uint16_t rows = static_cast<uint16_t>(x.key ? data_.kHeads : data_.qHeads);
        const uint32_t stride = data_.outputBnsd ? x.tokens * DIM : DIM;
        auto *coefficients = (__ubuf__ RopeT *)cache.GetPhyAddr() + (x.token - cacheStart) * CacheStride();
        for (uint16_t t = 0; t < x.tokens; ++t) {
            const uint32_t inputBase = static_cast<uint32_t>(t) * rows * DIM;
            const uint32_t outputBase = data_.outputBnsd ? t * DIM : inputBase;
            auto *cosine = coefficients + static_cast<uint32_t>(t) * CacheStride();
            auto *sine = cosine + data_.ropeCacheTokens * CacheStride();
            HeadRows r{
                out + outputBase, in + inputBase, nullptr, cosine, sine, map, sign, rows, stride, out + outputBase};
            if constexpr (INDEXED) {
                r.weight = (__ubuf__ Weight *)weights_.GetPhyAddr() + indexed_.Weight(x.token + t, x.key) * DIM;
                Compute128<Span::BothPartial, Pairing::Half, true>(r);
            } else if constexpr (saveNorm) {
                // Normalized K is enabled for R128 grouped Half or R32 Half.
                constexpr auto span = groupedHalf ? Span::BothFull : Span::LowPartial;
                constexpr auto pairing = groupedHalf ? Pairing::GroupedHalf : Pairing::Half;
                r.weight = (__ubuf__ Weight *)weights_.GetPhyAddr() + DIM;
                r.cache = (__ubuf__ T *)normalized.GetPhyAddr() + outputBase;
                Compute128<span, pairing, true, true>(r);
            } else if (normMode == NormMode::Bf16Gain || data_.normType == 3) {
                r.weight = (__ubuf__ Weight *)weights_.GetPhyAddr() + (x.key ? DIM : 0);
                ComputeRows<true>(r);
            } else {
                ComputeRows<false>(r);
            }
        }
        input_.FreeTensor(input);
        queue.EnQue(output);
        output = queue.DeQue<T>(); // Vector -> MTE3.
        Store(x.key ? key_ : query_, output, x, rows);
        queue.FreeTensor(output);
        outputSlot_ = next;
        if constexpr (saveNorm) {
            auto &cacheQueue = output_[next];
            cacheQueue.EnQue(normalized);
            normalized = cacheQueue.DeQue<T>();
            Store(kCache_, normalized, x, rows);
            cacheQueue.FreeTensor(normalized);
            outputSlot_ = (next + 1) % OUTPUT_SLOTS_950;
        }
    }

    __aicore__ inline void Store(const GlobalTensor<T> &dst, const LocalTensor<T> &src, const Task &x, uint16_t heads) {
        const int64_t batch = x.token / data_.seq, sequence = x.token % data_.seq;
        if (data_.outputBnsd) {
            const int64_t base = (batch * heads * data_.seq + sequence) * DIM;
            dma950::Store(dst[base], src, heads, x.tokens * ROW_BYTES, 0,
                static_cast<uint64_t>(data_.seq - x.tokens) * ROW_BYTES);
        } else {
            dma950::Store(dst[x.token * heads * DIM], src, x.tokens, heads * ROW_BYTES, 0, 0);
        }
    }

    __aicore__ inline void CopyInValue(const Task &x) {
        const uint16_t n = x.tokens, rows = static_cast<uint16_t>(data_.vHeads);
        const int64_t first = data_.qHeads + data_.kHeads;
        auto value = valueQueue_.AllocTensor<T>();
        if constexpr (INDEXED) {
            indexed_.Load(value, packed_, x.token, x.tokens, 2);
        } else if (static_cast<InputLayout>(data_.inputLayout) != InputLayout::Packed) {
            CopyInInterleaved(value, x, 2, data_.outputBnsd);
        } else if (!data_.outputBnsd) {
            dma950::Load(value, packed_[(x.token * totalHeads_ + first) * DIM], n, rows * ROW_BYTES,
                static_cast<uint64_t>(totalHeads_ - rows) * ROW_BYTES, 0);
        } else {
            for (uint16_t t = 0; t < n; ++t) {
                dma950::Load(value[t * DIM], packed_[((x.token + t) * totalHeads_ + first) * DIM], rows, ROW_BYTES, 0,
                    (n - 1) * ROW_BYTES / dma950::UB_BLOCK_BYTES);
            }
        }
        valueQueue_.EnQue(value);
    }

    __aicore__ inline void CopyOutValue(const Task &x) {
        auto value = valueQueue_.DeQue<T>(); // MTE2 -> MTE3, after the corresponding K store.
        Store(value_, value, x, static_cast<uint16_t>(data_.vHeads));
        valueQueue_.FreeTensor(value); // MTE3 -> MTE2 before next allocation.
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> input_;
    TQue<QuePosition::VECOUT, 1> output_[OUTPUT_SLOTS_950];
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> valueQueue_;
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TQue<QuePosition::VECIN, 1> ropeQueue_[ROPE_CACHE_SLOTS_950];
    TBuf<QuePosition::VECCALC> maps_;
    IndexedRows950<INDEXED> indexed_;
    LocalTensor<Weight> weights_;
    GlobalTensor<Weight> qw_, kw_;
    GlobalTensor<T> packed_, query_, key_, value_, kCache_;
    GlobalTensor<RopeT> cos_, sin_;
    EagleSplitNormRopeConcatV2CommonTilingData data_;
    int64_t totalHeads_;
    uint32_t outputSlot_ = 0;
};
} // namespace eagle_snrc_v2
#endif
#endif

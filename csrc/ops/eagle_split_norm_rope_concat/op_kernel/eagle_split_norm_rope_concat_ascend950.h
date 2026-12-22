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

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_ASCEND950_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_ASCEND950_H
#include "eagle_split_norm_rope_concat_config_950.h"
#include "eagle_split_norm_rope_concat_vector_950.h"
#include "eagle_split_norm_rope_concat_dma_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc {
using namespace AscendC;

// Each core owns a contiguous token interval, split at batch boundaries.
// Q/K advance independently inside each shared coefficient window; V has its
// own tile and may advance beyond that window without consuming coefficients.
template <typename T, bool normOutFp32, uint32_t DIM, typename TilingData = EagleSplitNormRopeConcatTilingData,
    uint32_t qBits = 0, uint32_t kBits = 0, uint32_t vBits = 0>
class EagleSplitNormRopeConcatAscend950 {
  public:
    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query,
        GM_ADDR key, GM_ADDR value, const TilingData &tiling, GM_ADDR qs = nullptr, GM_ADDR ks = nullptr,
        GM_ADDR vs = nullptr) {
        data_ = tiling;
        totalHeads_ = data_.qHeads + data_.kHeads + data_.vHeads;
        packed_.SetGlobalBuffer((__gm__ T *)qkv);
        qw_.SetGlobalBuffer((__gm__ T *)qw);
        kw_.SetGlobalBuffer((__gm__ T *)kw);
        cos_.SetGlobalBuffer((__gm__ T *)cos);
        sin_.SetGlobalBuffer((__gm__ T *)sin);
        if constexpr (qBits) {
            qData_.SetGlobalBuffer((__gm__ uint8_t *)query);
            qScale_.SetGlobalBuffer((__gm__ uint8_t *)qs);
        } else {
            query_.SetGlobalBuffer((__gm__ T *)query);
        }
        if constexpr (kBits) {
            kData_.SetGlobalBuffer((__gm__ uint8_t *)key);
            kScale_.SetGlobalBuffer((__gm__ uint8_t *)ks);
        } else {
            key_.SetGlobalBuffer((__gm__ T *)key);
        }
        const uint32_t qRows = data_.tokenTileQ * data_.qHeads;
        const uint32_t kRows = data_.tokenTileK * data_.kHeads;
        const auto workspace = MxWorkspace(qRows > kRows ? qRows : kRows, DIM, qBits || kBits, vBits, data_.outputBnsd);
        if constexpr (qBits || kBits || vBits) {
            scratchGroups_ = workspace.groups;
            pipe_.InitBuffer(quantScratch_, workspace.scratchBytes);
        }
        pipe_.InitBuffer(input_, 2, workspace.inputBytes);
        if constexpr (qBits || kBits) {
            const auto qo = QuantSlotBytes(data_.tokenTileQ, data_.qHeads, DIM, qBits != 0, data_.outputBnsd);
            const auto ko = QuantSlotBytes(data_.tokenTileK, data_.kHeads, DIM, kBits != 0, data_.outputBnsd);
            for (uint32_t slot = 0; slot < OUTPUT_SLOTS_950; ++slot) {
                pipe_.InitBuffer(output_[slot], 1, qo > ko ? qo : ko);
            }
        }
        if constexpr (vBits) {
            vData_.SetGlobalBuffer((__gm__ uint8_t *)value);
            vScale_.SetGlobalBuffer((__gm__ uint8_t *)vs);
            pipe_.InitBuffer(valueIn_, 1, workspace.valueBytes);
            pipe_.InitBuffer(valueOut_, 1, ValueQuantBytes(DIM));
        } else {
            value_.SetGlobalBuffer((__gm__ T *)value);
            pipe_.InitBuffer(valueQueue_, 1, data_.tokenTileV * data_.vHeads * ROW_BYTES);
        }
        pipe_.InitBuffer(weightQueue_, 1, 2 * ROW_BYTES);
        pipe_.InitBuffer(maps_, 3 * DIM * sizeof(uint32_t));
        // ReadCoefficients masks invalid columns but issues full row loads.
        const uint32_t guardBytes = ((DIM - CacheStride()) * sizeof(T) + 31) / 32 * 32;
        const uint32_t cacheBytes = 2 * data_.ropeCacheTokens * CacheStride() * sizeof(T) + guardBytes;
        for (uint32_t slot = 0; slot < ROPE_CACHE_SLOTS_950; ++slot) {
            pipe_.InitBuffer(ropeQueue_[slot], 1, cacheBytes);
        }
        outputSlot_ = 0;
        PrepareMaps();
        if (data_.normType == 3) {
            weights_ = weightQueue_.AllocTensor<T>();
            DataCopy(weights_, qw_, DIM);
            DataCopy(weights_[DIM], kw_, DIM);
            weightQueue_.EnQue(weights_);
            weights_ = weightQueue_.DeQue<T>();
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
        if constexpr (vBits) {
            ProcessQuantizedValue();
        }
    }

  private:
    __aicore__ inline uint32_t CacheStride() { return DIM == 64 ? DIM : data_.ropeWidth; }
    static constexpr uint32_t ROW_BYTES = DIM * sizeof(T);
    static constexpr uint32_t V_DATA_BYTES = V_TILE_TOKENS * DIM * vBits / 8;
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
        auto cache = ropeQueue_[slot].AllocTensor<T>(); // Vector -> MTE2 on slot reuse.
        const int64_t first = data_.ropeBatch == 1 ? begin % data_.seq : begin;
        const uint32_t widthBytes = data_.ropeWidth * sizeof(T);
        // Keep the multi-segment DMA API: one submission per coefficient table,
        // packed GM rows and continuous cos/sin UB regions, both gaps zero.
        const uint32_t gap = CacheStride() * sizeof(T) / 32 - (widthBytes + 31) / 32;
        dma950::Load(cache, cos_[first * data_.ropeWidth], count, widthBytes, 0, gap);
        dma950::Load(
            cache[data_.ropeCacheTokens * CacheStride()], sin_[first * data_.ropeWidth], count, widthBytes, 0, gap);
        ropeQueue_[slot].EnQue(cache);
    }

    __aicore__ inline void ProcessBatch(int64_t begin, int64_t end) {
        uint32_t slot = 0;
        int64_t valuePosition = begin;
        CopyInRope(slot, begin, Count(begin, end, data_.ropeCacheTokens));
        while (begin < end) {
            const int64_t windowEnd = begin + Count(begin, end, data_.ropeCacheTokens);
            const uint32_t nextSlot = (slot + 1) % ROPE_CACHE_SLOTS_950;
            // The next cache slot is distinct from the current Q/K readers.
            if (windowEnd < end) {
                CopyInRope(nextSlot, windowEnd, Count(windowEnd, end, data_.ropeCacheTokens));
            }
            auto cache = ropeQueue_[slot].DeQue<T>(); // MTE2 -> Vector for this window.
            ProcessWindow(begin, windowEnd, end, valuePosition, cache);
            // Both Q and K cursors reached windowEnd; Free/Alloc also protects
            // their outstanding VF reads before a later MTE2 refill.
            ropeQueue_[slot].FreeTensor(cache);
            begin = windowEnd;
            slot = nextSlot;
        }
    }

    __aicore__ inline void ProcessWindow(
        int64_t begin, int64_t end, int64_t batchEnd, int64_t &valuePosition, const LocalTensor<T> &cache) {
        int64_t query = begin, key = begin;
        bool preferKey = false;
        Task current = TakeTask(query, key, preferKey, end);
        CopyInNorm(current);
        while (current.tokens > 0) {
            const Task next = TakeTask(query, key, preferKey, end);
            if (next.tokens > 0) {
                CopyInNorm(next);
            }
            Task valueTask{valuePosition, 0, true};
            if constexpr (vBits == 0) {
                if (current.key && valuePosition < current.token + current.tokens) {
                    valueTask.tokens = Count(valuePosition, batchEnd, data_.tokenTileV);
                    CopyInValue(valueTask);
                }
            }
            ComputeAndStore(current, begin, cache);
            if constexpr (vBits == 0) {
                if (valueTask.tokens > 0) {
                    CopyOutValue(valueTask);
                    valuePosition += valueTask.tokens;
                }
                while (current.key && valuePosition < current.token + current.tokens) {
                    valueTask = {valuePosition, Count(valuePosition, batchEnd, data_.tokenTileV), true};
                    CopyInValue(valueTask);
                    CopyOutValue(valueTask);
                    valuePosition += valueTask.tokens;
                }
            }
            current = next;
        }
    }

    __aicore__ inline void CopyInNorm(const Task &x) {
        auto input = input_.AllocTensor<T>();
        const int64_t heads = x.key ? data_.kHeads : data_.qHeads;
        const int64_t first = x.key ? data_.qHeads : 0;
        // All branches normalize in place. Pretranspose BNSD on load so
        // writing one token cannot overwrite another token's source.
        if (data_.outputBnsd) {
            for (uint16_t t = 0; t < x.tokens; ++t) {
                dma950::Load(input[t * DIM], packed_[((x.token + t) * totalHeads_ + first) * DIM], heads, ROW_BYTES, 0,
                    (x.tokens - 1) * ROW_BYTES / dma950::UB_BLOCK_BYTES);
            }
        } else {
            dma950::Load(input, packed_[(x.token * totalHeads_ + first) * DIM], x.tokens, heads * ROW_BYTES,
                static_cast<uint64_t>(totalHeads_ - heads) * ROW_BYTES, 0);
        }
        input_.EnQue<QuePosition::GM, QuePosition::VECIN>(input);
    }

    __aicore__ inline void PrepareMaps() {
        auto partner = maps_.Get<uint32_t>();
        auto cache = partner[DIM];
        auto signs = maps_.Get<float>()[2 * DIM];
        const uint32_t half = data_.rotaryDim / 2;
        for (uint32_t d = 0; d < DIM; ++d) {
            uint32_t p = d, c = 0;
            float sign = 1.0f;
            if (d < data_.rotaryDim) {
                if (data_.ropeType == 0) {
                    p = d ^ 1U;
                    sign = (d & 1U) == 0 ? -1.0f : 1.0f;
                    c = data_.ropeWidth == data_.rotaryDim ? d : d / 2;
                } else {
                    p = d < half ? d + half : d - half;
                    sign = d < half ? -1.0f : 1.0f;
                    c = data_.ropeWidth == data_.rotaryDim ? d : d % half;
                }
            }
            partner.SetValue(d, p);
            cache.SetValue(d, c);
            signs.SetValue(d, sign);
        }
        const auto event = pipe_.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    template <reg950::RotarySpan span, bool affine>
    __aicore__ inline void ComputeFourRows(__ubuf__ T *out, __ubuf__ T *in, __ubuf__ T *weight, __ubuf__ T *cosine,
        __ubuf__ T *sine, __ubuf__ uint32_t *map, __ubuf__ float *sign, uint16_t rows, uint32_t inputStride,
        uint32_t stride) {
        if (data_.ropeType == 0) {
            asc_vf_call<reg950::ComputeFour<T, span, false, affine, normOutFp32>>(out, in, weight, cosine, sine, map,
                map + DIM, sign, rows, data_.rotaryDim, data_.ropeWidth, data_.eps, inputStride, stride);
        } else {
            asc_vf_call<reg950::ComputeFour<T, span, true, affine, normOutFp32>>(out, in, weight, cosine, sine, map,
                map + DIM, sign, rows, data_.rotaryDim, data_.ropeWidth, data_.eps, inputStride, stride);
        }
    }

    template <bool affine>
    __aicore__ inline void ComputeRows(__ubuf__ T *out, __ubuf__ T *in, __ubuf__ T *weight, __ubuf__ T *cosine,
        __ubuf__ T *sine, __ubuf__ uint32_t *map, __ubuf__ float *sign, uint16_t rows, uint32_t inputStride,
        uint32_t stride) {
        using Span = reg950::RotarySpan;
        if constexpr (DIM == 64) {
            // D=64 tiles hold at most two tokens. Only full BNSD tiles interleave two rows per head.
            if (inputStride == DIM) {
                asc_vf_call<reg950::Compute64<T, affine, normOutFp32, DIM>>(
                    out, in, weight, cosine, sine, map, map + DIM, sign, rows, data_.rotaryDim, data_.eps);
            } else {
                asc_vf_call<reg950::Compute64<T, affine, normOutFp32, 2 * DIM>>(
                    out, in, weight, cosine, sine, map, map + DIM, sign, rows, data_.rotaryDim, data_.eps);
            }
        } else if (data_.rotaryDim < reg950::LANES) {
            ComputeFourRows<Span::LowPartial, affine>(
                out, in, weight, cosine, sine, map, sign, rows, inputStride, stride);
        } else if (data_.rotaryDim == reg950::LANES) {
            ComputeFourRows<Span::LowFull, affine>(out, in, weight, cosine, sine, map, sign, rows, inputStride, stride);
        } else if (data_.rotaryDim < DIM) {
            ComputeFourRows<Span::BothPartial, affine>(
                out, in, weight, cosine, sine, map, sign, rows, inputStride, stride);
        } else {
            ComputeFourRows<Span::BothFull, affine>(
                out, in, weight, cosine, sine, map, sign, rows, inputStride, stride);
        }
    }

    template <uint32_t bits>
    __aicore__ inline void QuantTile(
        __ubuf__ bfloat16_t *src, __ubuf__ int8_t *dst, const Task &x, uint16_t heads, const OutputLayout950 &layout) {
        auto *maxima = (__ubuf__ uint16_t *)quantScratch_.Get<uint16_t>().GetPhyAddr();
        auto *recip = maxima + scratchGroups_;
        auto *scales = dst + layout.dataBytes;
        const uint32_t elements = x.tokens * heads * DIM;
        const uint32_t groups = elements / 32;
        const uint16_t chunks = (elements + 255) / 256;
        const uint16_t runs = (groups + 127) / 128;
        const uint32_t headBytes = x.tokens * (DIM / 32);
        const bool pad = data_.outputBnsd && headBytes != layout.scaleHeadStride;
        auto *dense = pad ? reinterpret_cast<__ubuf__ int8_t *>(recip + scratchGroups_) : scales;
        PipeBarrier<PIPE_V>();
        asc_vf_call<reg950::StageMax>(src, maxima, chunks);
        PipeBarrier<PIPE_V>();
        asc_vf_call<reg950::StageScale<bits>>(maxima, recip, dense, runs, groups);
        PipeBarrier<PIPE_V>();
        if constexpr (bits == 4) {
            asc_vf_call<reg950::StageFP4>(src, recip, dst, chunks, elements);
        } else {
            asc_vf_call<reg950::StageFP8>(src, recip, dst, chunks, elements);
        }
        if (pad) {
            const uint16_t blocks = (headBytes + 255) / 256;
            asc_vf_call<reg950::PadHeadScales>(dense, scales, heads, headBytes, layout.scaleHeadStride, blocks);
        }
    }

    __aicore__ inline void ComputeAndStore(const Task &x, int64_t cacheStart, const LocalTensor<T> &cache) {
        if constexpr (qBits == kBits) {
            ComputeBranch<qBits>(x, cacheStart, cache);
        } else if (x.key) {
            ComputeBranch<kBits>(x, cacheStart, cache);
        } else {
            ComputeBranch<qBits>(x, cacheStart, cache);
        }
    }

    template <uint32_t bits>
    __aicore__ inline void ComputeBranch(const Task &x, int64_t cacheStart, const LocalTensor<T> &cache) {
        auto input = input_.DeQue<QuePosition::GM, QuePosition::VECIN, T>();
        auto *in = (__ubuf__ T *)input.GetPhyAddr();
        auto *map = (__ubuf__ uint32_t *)maps_.Get<uint32_t>().GetPhyAddr();
        auto *sign = (__ubuf__ float *)(map + 2 * DIM);
        const uint16_t rows = static_cast<uint16_t>(x.key ? data_.kHeads : data_.qHeads);
        const uint32_t stride = data_.outputBnsd ? x.tokens * DIM : DIM;
        auto *coefficients = (__ubuf__ T *)cache.GetPhyAddr() + (x.token - cacheStart) * CacheStride();
        for (uint16_t t = 0; t < x.tokens; ++t) {
            auto *row = in + static_cast<uint32_t>(t) * (data_.outputBnsd ? 1 : rows) * DIM;
            auto *cosine = coefficients + static_cast<uint32_t>(t) * CacheStride();
            auto *sine = cosine + data_.ropeCacheTokens * CacheStride();
            if (data_.normType == 3) {
                auto *weight = (__ubuf__ T *)weights_.GetPhyAddr() + (x.key ? DIM : 0);
                ComputeRows<true>(row, row, weight, cosine, sine, map, sign, rows, stride, stride);
            } else {
                ComputeRows<false>(row, row, nullptr, cosine, sine, map, sign, rows, stride, stride);
            }
        }
        if constexpr (bits) {
            const auto layout = OutputLayout(x.tokens, rows, DIM, bits, data_.outputBnsd);
            auto &queue = output_[outputSlot_];
            auto output = queue.AllocTensor<uint8_t>();
            QuantTile<bits>(in, (__ubuf__ int8_t *)output.GetPhyAddr(), x, rows, layout);
            queue.EnQue(output);
            output = queue.DeQue<uint8_t>(); // V -> MTE3 also fences the last read of input.
            input_.FreeTensor(input);
            StoreMx<bits>(x.key ? kData_ : qData_, x.key ? kScale_ : qScale_, output, x, rows, layout);
            queue.FreeTensor(output);
            outputSlot_ = (outputSlot_ + 1) % OUTPUT_SLOTS_950;
        } else {
            const auto event = pipe_.FetchEventID(HardEvent::V_MTE3);
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
            Store(x.key ? key_ : query_, input, x, rows);
            input_.FreeTensor(input); // TQueBind delays the next MTE2 reuse until MTE3 completes.
        }
    }

    __aicore__ inline void Store(const GlobalTensor<T> &dst, const LocalTensor<T> &src, const Task &x, uint16_t heads) {
        // Only the original op registers a second tiling type for partitioned stores.
        if constexpr (!IsSameType<TilingData, EagleSplitNormRopeConcatTilingData>::value) {
            const uint32_t localHeads = heads / data_.numHeadPartitions;
            const uint32_t rowBytes = localHeads * ROW_BYTES;
            // Adjacent rank slices in GM are one full sequence apart.
            for (uint16_t t = 0; t < x.tokens; ++t) {
                dma950::Store(dst[(x.token + t) * localHeads * DIM], src[t * heads * DIM], data_.numHeadPartitions,
                    rowBytes, 0, static_cast<uint64_t>(data_.seq - 1) * rowBytes);
            }
            return;
        }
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
        auto &queue = valueQueue_;
        auto value = queue.template AllocTensor<T>();
        if (!data_.outputBnsd) {
            dma950::Load(value, packed_[(x.token * totalHeads_ + first) * DIM], n, rows * ROW_BYTES,
                static_cast<uint64_t>(totalHeads_ - rows) * ROW_BYTES, 0);
        } else {
            for (uint16_t t = 0; t < n; ++t) {
                dma950::Load(value[t * DIM], packed_[((x.token + t) * totalHeads_ + first) * DIM], rows, ROW_BYTES, 0,
                    (n - 1) * ROW_BYTES / dma950::UB_BLOCK_BYTES);
            }
        }
        queue.EnQue(value);
    }

    template <uint32_t bits>
    __aicore__ inline void StoreMx(const GlobalTensor<uint8_t> &dst, const GlobalTensor<uint8_t> &scales,
        const LocalTensor<uint8_t> &src, const Task &x, uint16_t heads, const OutputLayout950 &layout) {
        constexpr uint32_t rowBytes = DIM * bits / 8;
        constexpr uint32_t groups = DIM / 32;
        const bool bnsd = data_.outputBnsd;
        const int64_t first = bnsd ? x.token / data_.seq * heads * data_.seq + x.token % data_.seq : x.token * heads;
        const uint16_t blocks = bnsd ? heads : 1;
        const uint32_t rows = bnsd ? x.tokens : x.tokens * heads;
        const uint64_t gap = bnsd ? data_.seq - x.tokens : 0;
        // DataCopyPad rounds each source block up to 32 B, matching scaleHeadStride.
        dma950::Store(dst[first * rowBytes], src, blocks, rows * rowBytes, 0, gap * rowBytes);
        dma950::Store(scales[first * groups], src[layout.dataBytes], blocks, rows * groups, 0, gap * groups);
    }

    __aicore__ inline void CopyOutValue(const Task &x) {
        auto value = valueQueue_.DeQue<T>();
        Store(value_, value, x, data_.vHeads);
        valueQueue_.FreeTensor(value);
    }

    // Q/K core intervals and RoPE windows can split an S group. Assign whole
    // (batch, 64-token window, head) tiles independently so scales have one writer.
    __aicore__ inline void ProcessQuantizedValue() {
        const int64_t windows = (data_.seq + V_TILE_TOKENS - 1) / V_TILE_TOKENS;
        const int64_t tasks = data_.batch * windows * data_.vHeads;
        constexpr uint32_t rowBytes = DIM * vBits / 8;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t head = task % data_.vHeads;
            const int64_t window = task / data_.vHeads % windows;
            const int64_t batch = task / data_.vHeads / windows;
            const int64_t start = window * V_TILE_TOKENS;
            const uint16_t rows = Count(start, data_.seq, V_TILE_TOKENS);
            const uint16_t firstRows = rows < V_GROUP_TOKENS ? rows : V_GROUP_TOKENS;
            const int64_t token = batch * data_.seq + start;
            const int64_t inputRow = token * totalHeads_ + data_.qHeads + data_.kHeads + head;
            auto input = valueIn_.AllocTensor<T>();
            dma950::Load(input, packed_[inputRow * DIM], rows, ROW_BYTES, (totalHeads_ - 1) * ROW_BYTES, 0);
            valueIn_.EnQue(input);
            input = valueIn_.DeQue<T>();
            auto output = valueOut_.AllocTensor<uint8_t>();
            auto *src = reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr());
            auto *dst = reinterpret_cast<__ubuf__ int8_t *>(output.GetPhyAddr());
            auto *scales = reinterpret_cast<__ubuf__ uint16_t *>(dst + V_DATA_BYTES);
            const uint16_t secondRows = rows - firstRows;
            auto *maxima = (__ubuf__ uint16_t *)quantScratch_.Get<uint16_t>().GetPhyAddr();
            auto *recip = maxima + scratchGroups_;
            PipeBarrier<PIPE_V>();
            asc_vf_call<reg950::StageMaxS<DIM>>(src, maxima, firstRows, secondRows);
            PipeBarrier<PIPE_V>();
            asc_vf_call<reg950::StageScaleS<DIM, vBits>>(maxima, recip, scales);
            PipeBarrier<PIPE_V>();
            if constexpr (vBits == 4) {
                asc_vf_call<reg950::StageFP4S<DIM>>(src, recip, dst, firstRows, secondRows);
            } else {
                asc_vf_call<reg950::StageFP8S<DIM>>(src, recip, dst, firstRows, secondRows);
            }
            valueIn_.FreeTensor(input);
            valueOut_.EnQue(output);
            output = valueOut_.DeQue<uint8_t>();
            const int64_t batchHead = batch * data_.vHeads + head;
            const int64_t row = data_.outputBnsd ? batchHead * data_.seq + start : token * data_.vHeads + head;
            const int64_t scaleRow = data_.outputBnsd ? batchHead * windows + window : task;
            const uint64_t gap = data_.outputBnsd ? 0 : (data_.vHeads - 1) * rowBytes;
            dma950::Store(vData_[row * rowBytes], output, rows, rowBytes, 0, gap);
            dma950::Store(vScale_[scaleRow * 2 * DIM], output[V_DATA_BYTES], 1, 2 * DIM, 0, 0);
            valueOut_.FreeTensor(output);
        }
    }

    uint32_t scratchGroups_ = 0;
    TBuf<QuePosition::VECCALC> quantScratch_;
    TQue<QuePosition::VECIN, 1> valueIn_;
    TQue<QuePosition::VECOUT, 1> valueOut_;
    GlobalTensor<uint8_t> qData_, kData_, vData_, qScale_, kScale_, vScale_;
    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> input_;
    TQue<QuePosition::VECOUT, 1> output_[OUTPUT_SLOTS_950];
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> valueQueue_;
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TQue<QuePosition::VECIN, 1> ropeQueue_[ROPE_CACHE_SLOTS_950];
    TBuf<QuePosition::VECCALC> maps_;
    LocalTensor<T> weights_;
    GlobalTensor<T> packed_, qw_, kw_, cos_, sin_, query_, key_, value_;
    TilingData data_;
    int64_t totalHeads_;
    uint32_t outputSlot_ = 0;
};
} // namespace eagle_snrc
#endif
#endif

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "kernel_operator.h"
#include "transfer.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "The MLA CP KV pipeline requires Atlas A2/A3"
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "full_tiling.h"
#include "kvb_bsnd.h"

namespace {
using namespace AscendC;
using namespace Catlass;
using namespace MlaCpPipeline;

constexpr uint32_t kQueryM = 128;
constexpr uint32_t kQueryN = 256;
constexpr uint32_t kNormRows = 16;
constexpr uint16_t kQaReady = 3;
constexpr uint16_t kQNormReady = 4;

class ResidentQuery
    : public Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<true>, GemmShape<kQueryM, kQueryN, 128>,
          GemmShape<kQueryM, kQueryN, 64>, Gemm::GemmType<bfloat16_t, layout::RowMajor>,
          Gemm::GemmType<bfloat16_t, layout::ColumnMajor>, Gemm::GemmType<bfloat16_t, layout::RowMajor>> {
    using Row = layout::RowMajor;
    using Col = layout::ColumnMajor;
    using Act = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Col>;
    using Base = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<true>, GemmShape<kQueryM, kQueryN, 128>,
        GemmShape<kQueryM, kQueryN, 64>, Act, Weight, Act>;
    static constexpr uint32_t kPanel = 256;
    static constexpr uint32_t kMicro = 64;
    static constexpr uint32_t kPanelBytes = kQueryM * kPanel * sizeof(bfloat16_t);
    static constexpr int32_t kAEvents[] = {EVENT_ID4, EVENT_ID5};
    static_assert(2 * kPanelBytes + kQRank * kQueryN * sizeof(bfloat16_t) <= Arch::AtlasA2::L1_SIZE);

  public:
    __aicore__ inline explicit ResidentQuery(Arch::Resource<Arch::AtlasA2> &resource)
        : Base(resource), nextA_(resource.l1Buf.template GetBufferByByte<bfloat16_t>(kPanelBytes)),
          resident_(resource.l1Buf.template GetBufferByByte<bfloat16_t>(2 * kPanelBytes)) {
        SetFlag<HardEvent::MTE1_MTE2>(kAEvents[0]);
        SetFlag<HardEvent::MTE1_MTE2>(kAEvents[1]);
    }

    __aicore__ inline ~ResidentQuery() {
        WaitFlag<HardEvent::MTE1_MTE2>(kAEvents[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(kAEvents[1]);
    }

    __aicore__ inline void Run(GM_ADDR weightQb, GM_ADDR latent, GM_ADDR query, uint32_t rows) {
        GlobalTensor<bfloat16_t> weights, input, output;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weightQb));
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(latent));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(query));
        constexpr uint32_t projWidth = kHeads * kHead;
        const auto aLayout = LayoutAInL1::MakeLayout<bfloat16_t>(kQueryM, kPanel);
        const auto bLayout = LayoutBInL1::MakeLayout<bfloat16_t>(kQRank, kQueryN);
        for (uint32_t head = GetBlockIdx(); head < kHeads; head += GetBlockNum()) {
            // Only reduced-core launches reuse the resident L1 weight across heads.
            if (head >= GetBlockNum()) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            }
            copyGmToL1B(
                resident_, weights[static_cast<uint64_t>(head) * kQueryN * kQRank], bLayout, Col{kQRank, kQueryN});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            for (uint32_t row = 0; row < rows; row += kQueryM) {
                const uint32_t m = rows - row < kQueryM ? rows - row : kQueryM;
                const uint32_t alignedRows = RoundUp<L1AAlignHelper::M_ALIGNED>(m);
                const auto tile = input[static_cast<uint64_t>(row) * kQRank];
                // Three K panels per row tile alternate the starting L1 slot.
                if (row == 0) {
                    LoadA(tile, aLayout, m, 0, 0);
                }
                for (uint32_t panel = 0; panel < kQRank; panel += kPanel) {
                    const uint32_t slot = (row / kQueryM + panel / kPanel) & 1U;
                    if (panel + kPanel < kQRank) {
                        LoadA(tile, aLayout, m, panel + kPanel, slot ^ 1U);
                    } else if (row + kQueryM < rows) {
                        const uint32_t next = row + kQueryM;
                        const uint32_t count = rows - next < kQueryM ? rows - next : kQueryM;
                        LoadA(input[static_cast<uint64_t>(next) * kQRank], aLayout, count, 0, slot ^ 1U);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(kAEvents[slot]);
                    Compute(aLayout, bLayout, alignedRows, panel, slot);
                }
                auto cLayout = LayoutCInL0::MakeLayoutInL0C(MakeCoord(alignedRows, kQueryN));
                copyL0CToGm(output[static_cast<uint64_t>(row) * projWidth + static_cast<uint64_t>(head) * kHead],
                    l0CTensor, Row{m, kQueryN, projWidth}, cLayout, 0b11);
            }
        }
        // Drain the last L0C writeback before handing off the output.
        SetFlag<HardEvent::FIX_S>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    }

  private:
    __aicore__ inline LocalTensor<bfloat16_t> ASlot(uint32_t slot) { return slot == 0 ? l1ATensorList[0] : nextA_; }

    __aicore__ inline void LoadA(const GlobalTensor<bfloat16_t> &input, const LayoutAInL1 &aLayout, uint32_t rows,
        uint32_t panel, uint32_t slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(kAEvents[slot]);
        copyGmToL1A(ASlot(slot), input[panel], aLayout, Row{rows, kPanel, kQRank});
        SetFlag<HardEvent::MTE2_MTE1>(kAEvents[slot]);
    }

    __aicore__ inline void Compute(
        const LayoutAInL1 &aLayout, const LayoutBInL1 &bLayout, uint32_t rows, uint32_t panel, uint32_t slot) {
        const auto aMicro = LayoutAInL0::MakeLayout<bfloat16_t>(rows, kMicro);
        const auto bMicro = LayoutBInL0::MakeLayout<bfloat16_t>(kMicro, kQueryN);
        for (uint32_t offset = 0; offset < kPanel; offset += kMicro) {
            const uint32_t k = panel + offset;
            const auto l0a = l0ATensorList[l0AListId];
            const auto l0b = l0BTensorList[l0BListId];
            WaitFlag<HardEvent::M_MTE1>(l0AEventList[l0AListId]);
            copyL1ToL0A(l0a, ASlot(slot)[aLayout.GetOffset(MakeCoord(uint32_t{0}, offset))], aMicro, aLayout);
            WaitFlag<HardEvent::M_MTE1>(l0BEventList[l0BListId]);
            copyL1ToL0B(l0b, resident_[bLayout.GetOffset(MakeCoord(k, uint32_t{0}))], bMicro, bLayout);
            if (offset + kMicro == kPanel) {
                SetFlag<HardEvent::MTE1_MTE2>(kAEvents[slot]);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            tileMmad(l0CTensor, l0a, l0b, rows, kQueryN, kMicro, k == 0, k + kMicro == kQRank ? 0b11 : 0b10);
            SetFlag<HardEvent::M_MTE1>(l0BEventList[l0BListId]);
            SetFlag<HardEvent::M_MTE1>(l0AEventList[l0AListId]);
            l0AListId = (l0AListId + 1) % STAGES;
            l0BListId = (l0BListId + 1) % STAGES;
        }
    }

    LocalTensor<bfloat16_t> nextA_;
    LocalTensor<bfloat16_t> resident_;
};

__aicore__ inline void ProjectQuery(GM_ADDR weightQb, GM_ADDR latent, GM_ADDR query, uint32_t rows) {
    Arch::Resource<Arch::AtlasA2> resource;
    ResidentQuery(resource).Run(weightQb, latent, query, rows);
}

} // namespace

#include "front_projection.h"
#include "full_tiling.h"

namespace FullFront {

class QueryRotary {
    static constexpr uint32_t kRows = 4;
    static constexpr uint32_t kHeads = 20;
    static constexpr uint32_t kDim = 256;
    static constexpr uint32_t kWidth = 64;
    static constexpr uint32_t kHalf = 32;
    static constexpr uint32_t kRowElems = kHeads * kWidth;
    static constexpr uint32_t kElements = kRows * kRowElems;

  public:
    __aicore__ inline void Run(GM_ADDR cos, GM_ADDR sin, GM_ADDR output, uint32_t rows) {
        cos_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(cos));
        sin_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sin));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
        Prepare();
        const uint32_t lanes = GetSubBlockNum();
        const uint32_t laneRows = kQueryM / lanes;
        const uint32_t cube = GetBlockIdx() / lanes;
        const uint32_t lane = GetSubBlockIdx();
        for (uint32_t row = cube * kQueryM; row < rows; row += GetBlockNum() * kQueryM) {
            const uint32_t first = row + lane * laneRows;
            const uint32_t end = Min(rows, first + laneRows);
            for (uint32_t tile = first; tile < end; tile += kRows) {
                Rotate(tile, Min(kRows, end - tile));
            }
        }
        // Even lanes without output may have issued vector setup instructions.
        Sync<HardEvent::V_S>();
        Sync<HardEvent::MTE3_S>();
    }

  private:
    __aicore__ inline void Prepare() {
        pipe_.InitBuffer(tail_, kElements * sizeof(bfloat16_t));
        pipe_.InitBuffer(freq_, 2 * kRows * kHalf * sizeof(float));
        pipe_.InitBuffer(x_, kElements * sizeof(float));
        pipe_.InitBuffer(other_, kElements * sizeof(float));
        pipe_.InitBuffer(expanded_, kElements * sizeof(float));
        pipe_.InitBuffer(swap_, kElements * sizeof(uint32_t));
        pipe_.InitBuffer(pair_, kElements * sizeof(uint32_t));
        pipe_.InitBuffer(sign_, kWidth * sizeof(float));
        auto swap = swap_.Get<uint32_t>();
        auto pair = pair_.Get<uint32_t>();
        auto sign = sign_.Get<float>();
        for (uint32_t col = 0; col < kWidth; ++col) {
            swap.SetValue(col, (col ^ 1U) * sizeof(float));
            pair.SetValue(col, (col / 2) * sizeof(float));
            sign.SetValue(col, (col & 1U) ? 1.0F : -1.0F);
        }
        Sync<HardEvent::S_V>();
        auto swapInt = swap.ReinterpretCast<int32_t>();
        auto pairInt = pair.ReinterpretCast<int32_t>();
        for (uint32_t count = kWidth; count < kElements; count *= 2) {
            const uint32_t populated = Min(count, kElements - count);
            Adds(swapInt[count], swapInt, static_cast<int32_t>(count * sizeof(float)), populated);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t count = kWidth; count < kRowElems; count *= 2) {
            const uint32_t populated = Min(count, kRowElems - count);
            Adds(pairInt[count], pairInt, 0, populated);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t token = 1; token < kRows; ++token) {
            Adds(pairInt[token * kRowElems], pairInt, static_cast<int32_t>(token * kHalf * sizeof(float)), kRowElems);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Rotate(uint32_t first, uint32_t rows) {
        const uint32_t heads = rows * kHeads;
        const uint32_t count = heads * kWidth;
        auto bf = tail_.Get<bfloat16_t>();
        auto freq = freq_.Get<float>();
        auto x = x_.Get<float>();
        auto other = other_.Get<float>();
        auto expanded = expanded_.Get<float>();
        auto dst = output_[static_cast<uint64_t>(first) * kHeads * kDim + kDim - kWidth];
        MlaTransfer::Load(bf, dst, kWidth, heads, kDim - kWidth);
        MlaTransfer::Load(freq, cos_[static_cast<uint64_t>(first) * kHalf], rows * kHalf);
        MlaTransfer::Load(freq[kRows * kHalf], sin_[static_cast<uint64_t>(first) * kHalf], rows * kHalf);
        Sync<HardEvent::MTE2_V>();
        Cast(x, bf, RoundMode::CAST_NONE, count);
        Gather(expanded, freq, pair_.Get<uint32_t>(), 0U, count);
        PipeBarrier<PIPE_V>();
        Gather(other, x, swap_.Get<uint32_t>(), 0U, count);
        PipeBarrier<PIPE_V>();
        Mul(x, x, expanded, count);
        PipeBarrier<PIPE_V>();
        Gather(expanded, freq[kRows * kHalf], pair_.Get<uint32_t>(), 0U, count);
        PipeBarrier<PIPE_V>();
        Mul(expanded, expanded, sign_.Get<float>(), static_cast<uint64_t>(kWidth), static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        PipeBarrier<PIPE_V>();
        Mul(other, other, expanded, count);
        PipeBarrier<PIPE_V>();
        Add(x, x, other, count);
        PipeBarrier<PIPE_V>();
        Cast(bf, x, RoundMode::CAST_RINT, count);
        Sync<HardEvent::V_MTE3>();
        MlaTransfer::Store(dst, bf, kWidth, heads, kDim - kWidth);
        Sync<HardEvent::MTE3_MTE2>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> tail_, freq_, x_, other_, expanded_, swap_, pair_, sign_;
    GlobalTensor<float> cos_, sin_;
    GlobalTensor<bfloat16_t> output_;
};

} // namespace FullFront

#include <cstddef>

namespace {
using namespace AscendC;
using namespace Catlass;
using namespace MlaCpPipeline;

using Comm = Hccl<HcclServerType::HCCL_SERVER_TYPE_AICPU>;

// A failed AIV must not return past a pending AIC barrier, signal remote readiness,
// or consume recv. Raise a device exception instead of continuing the collective.
__aicore__ inline HcclHandle StartGather(
    Comm &comm, const MlaPrologNoAbsorbMc2TilingData &t, GM_ADDR packed, GM_ADDR recv, uint64_t chunkElements) {
    auto context = GetHcclContext<0>();
    if (context == nullptr) {
        printf("MLA MC2 rank=%u GetHcclContext returned null\n", t.rank);
        Trap();
    }
    comm.InitV2(context, &t);
    const auto size = comm.GetRankDim();
    if (size != 2) {
        printf("MLA MC2 rank=%u GetRankDim expected=2 actual=%u\n", t.rank, size);
        Trap();
    }
    const auto rank = comm.GetRankId();
    if (rank != t.rank) {
        printf("MLA MC2 GetRankId expected=%u actual=%u\n", t.rank, rank);
        Trap();
    }
    const auto status = comm.SetCcTilingV2(offsetof(MlaPrologNoAbsorbMc2TilingData, collective));
    if (status != 0) {
        printf("MLA MC2 rank=%u SetCcTilingV2 status=%d\n", rank, status);
        Trap();
    }
    const auto handle = comm.AllGather<true>(
        packed, recv, chunkElements, HcclDataType::HCCL_DATA_TYPE_BFP16, t.strideElements, t.rounds);
    if (handle < 0) {
        printf("MLA MC2 rank=%u AllGather handle=%d\n", rank, handle);
        Trap();
    }
    return handle;
}

__aicore__ inline void WaitGather(Comm &comm, HcclHandle handle, uint32_t rank, uint32_t wave) {
    const auto status = comm.Wait(handle);
    if (status != 0) {
        printf("MLA MC2 rank=%u Wait wave=%u handle=%d status=%d\n", rank, wave, handle, status);
        Trap();
    }
}

constexpr uint16_t kRemoteReady = 2;
constexpr uint32_t kCopyRows = 32;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

template <HardEvent Event> __aicore__ inline void Sync() {
    SetFlag<Event>(0);
    WaitFlag<Event>(0);
}

class Finish {
  public:
    __aicore__ inline void Run(
        GM_ADDR packed, GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR k, GM_ADDR v, const KvInterval &t) {
        GlobalTensor<bfloat16_t> input, key, value, pk, pv;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(packed));
        key.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
        pk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(prefixK));
        pv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(prefixV));
        TPipe pipe;
        TBuf<TPosition::VECCALC> staging;
        constexpr uint32_t copy = kCopyRows * kHead;
        pipe.InitBuffer(staging, copy * sizeof(bfloat16_t));
        auto ub = staging.Get<bfloat16_t>();
        const uint32_t cores = GetBlockNum() * GetSubBlockNum();
        for (uint32_t row = GetBlockIdx() * kCopyRows; row < t.rows; row += cores * kCopyRows) {
            const uint16_t count = Min(kCopyRows, t.rows - row);
            MlaTransfer::Load(ub, input[static_cast<uint64_t>(row) * kPacked + kLatent], kRope, count, kPacked - kRope);
            Sync<HardEvent::MTE2_MTE3>();
            for (uint32_t head = 0; head < kHeads; ++head) {
                MlaTransfer::Store(key[((static_cast<uint64_t>(t.offset) + row) * kHeads + head) * kHead + kContent],
                    ub, kRope, count, kHeads * kHead - kRope);
            }
            Sync<HardEvent::MTE3_MTE2>();
        }
        if (t.writeEdges) {
            const uint64_t elems = static_cast<uint64_t>(t.prefix) * kHeads * kHead;
            constexpr uint32_t prefixCopy = 16 * kHead;
            for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * prefixCopy; offset < elems;
                 offset += cores * prefixCopy) {
                const uint32_t count = elems - offset < prefixCopy ? static_cast<uint32_t>(elems - offset) : prefixCopy;
                MlaTransfer::Load(ub, pk[offset], count);
                Sync<HardEvent::MTE2_MTE3>();
                MlaTransfer::Store(key[offset], ub, count);
                Sync<HardEvent::MTE3_MTE2>();
                MlaTransfer::Load(ub, pv[offset], count);
                Sync<HardEvent::MTE2_MTE3>();
                MlaTransfer::Store(value[offset], ub, count);
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
        Sync<HardEvent::MTE3_S>();
    }
};
// In the joint ABI the prefix inputs only carry the logical prefix shape.
// Their contents are never read. Both rank-local segments are projected here.
// Local KV is ready before AllGather completes. Keep the first pass
// tile-aligned and fold short tails into it to avoid a pipeline restart.
__aicore__ inline uint32_t LocalJointCut(uint32_t rows, uint32_t prefix, uint32_t waves) {
    if (waves == 1) {
        return rows;
    }
    constexpr uint32_t tile = MlaKvBsnd::kTileM;
    constexpr uint32_t maxMergedTailTiles = 6;
    const uint32_t prefixRows = (prefix + 1) / 2;
    const uint32_t tiles = (rows - prefixRows + tile - 1) / tile;
    const uint32_t tail = tiles / 4;
    return tail <= maxMergedTailTiles ? rows : prefixRows + (tiles - tail) * tile;
}

template <bool Project>
__aicore__ inline void JointRank(MlaKvBsnd::KvHeadPipeline *kv, GM_ADDR input, GM_ADDR weight, GM_ADDR k, GM_ADDR v,
    uint32_t rank, uint32_t rows, uint32_t prefix, uint32_t begin, uint32_t end) {
    const uint32_t prefixChunk = (prefix + 1) / 2;
    const uint32_t imageChunk = rows - prefixChunk;
    const uint32_t prefixValid = Min(prefixChunk, prefix - rank * prefixChunk);
    for (uint32_t segment = 0; segment < 2; ++segment) {
        const bool image = segment != 0;
        const uint32_t segmentStart = image ? prefixChunk : 0;
        const uint32_t segmentRows = image ? imageChunk : prefixValid;
        const uint32_t first = begin > segmentStart ? begin : segmentStart;
        const uint32_t last = Min(end, segmentStart + segmentRows);
        if (first >= last) {
            continue;
        }
        const uint32_t count = last - first;
        const uint32_t offset = (image ? prefix + rank * imageChunk : rank * prefixChunk) + first - segmentStart;
        GM_ADDR src = input + static_cast<uint64_t>(first) * kPacked * sizeof(bfloat16_t);
        if constexpr (Project) {
            kv->Project(src, weight, k, v, count, offset, kPacked);
        } else {
            const KvInterval interval{count, offset, 0, 0, 0, 0};
            Finish{}.Run(src, nullptr, nullptr, k, v, interval);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void mla_prolog_no_absorb_mc2(GM_ADDR hidden, GM_ADDR wa, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR gammaKv, GM_ADDR weight, GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR wqa, GM_ADDR wqb, GM_ADDR gammaQ,
    GM_ADDR k, GM_ADDR v, GM_ADDR q, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MlaPrologNoAbsorbMc2TilingData);
    GET_TILING_DATA(t, tiling);
    GM_ADDR packed = GetUserWorkspace(workspace);
    const uint64_t chunkElements = static_cast<uint64_t>(t.interval.rows) * kPacked;
    const uint32_t waves = t.rounds ? t.rounds : 1;
    const uint64_t rankElements = chunkElements * waves;
    const uint64_t chunkBytes = chunkElements * sizeof(bfloat16_t);
    const uint64_t rankBytes = rankElements * sizeof(bfloat16_t);
    const uint32_t peer = 1 - t.rank;
    const uint32_t rows = t.interval.rows * waves;
    GM_ADDR recv = packed + rankBytes;
    const uint64_t strideBytes = t.strideElements * sizeof(bfloat16_t);
    GM_ADDR qLatent = recv + 2 * strideBytes;
    if ASCEND_IS_AIC {
        FullFront::Projection(hidden, wa, packed, wqa, qLatent, rows).Run();
    }
    if ASCEND_IS_AIV {
        FullFront::RotaryTail{}.Run(cos, sin, gammaKv, packed, qLatent, gammaQ, rows);
    }
    SyncAll<false>();
    if (t.interval.writeEdges == 0) {
        // Peer ranges still follow the HCCL chunks.
        const uint32_t localCut = LocalJointCut(rows, t.interval.prefix, waves);
        if ASCEND_IS_AIC {
            ProjectQuery(wqb, qLatent, q, rows);
            SyncAll<false>();
            Arch::Resource<Arch::AtlasA2> resource;
            MlaKvBsnd::KvHeadPipeline kv(resource);
            for (uint32_t wave = 0; wave < waves; ++wave) {
                const uint32_t begin = wave * t.interval.rows;
                const uint32_t end = begin + t.interval.rows;
                JointRank<true>(&kv, packed, weight, k, v, t.rank, rows, t.interval.prefix, wave == 0 ? 0 : localCut,
                    wave == 0 ? localCut : rows);
                SyncAll<false>();
                JointRank<true>(
                    &kv, recv + peer * strideBytes, weight, k, v, peer, rows, t.interval.prefix, begin, end);
            }
        }
        if ASCEND_IS_AIV {
            Comm comm;
            const auto handle = StartGather(comm, t, packed, recv, chunkElements);
            JointRank<false>(nullptr, packed, weight, k, v, t.rank, rows, t.interval.prefix, 0, localCut);
            SyncAll<false>();
            FullFront::QueryRotary{}.Run(cos, sin, q, rows);
            for (uint32_t wave = 0; wave < waves; ++wave) {
                const uint32_t begin = wave * t.interval.rows;
                const uint32_t end = begin + t.interval.rows;
                if (wave != 0) {
                    JointRank<false>(nullptr, packed, weight, k, v, t.rank, rows, t.interval.prefix, localCut, rows);
                }
                WaitGather(comm, handle, t.rank, wave);
                SyncAll<false>();
                JointRank<false>(
                    nullptr, recv + peer * strideBytes, weight, k, v, peer, rows, t.interval.prefix, begin, end);
            }
            SyncAll<true>();
            comm.Finalize();
        }
        return;
    }
    KvInterval local = t.interval, remote = t.interval;
    local.offset = t.interval.prefix + t.rank * t.interval.rows * t.rounds;
    remote.offset = t.interval.prefix + peer * t.interval.rows * t.rounds;
    remote.writeEdges = 0;

    if ASCEND_IS_AIC {
        ProjectQuery(wqb, qLatent, q, rows);
        SyncAll<false>();
        Arch::Resource<Arch::AtlasA2> kvResource;
        MlaKvBsnd::KvHeadPipeline kv(kvResource);
        for (uint32_t round = 0; round < t.rounds; ++round) {
            kv.Project(packed + round * chunkBytes, weight, k, v, local.rows, local.offset, kPacked);
            CrossCoreWaitFlag<0x2, PIPE_M>(kRemoteReady);
            kv.Project(
                recv + peer * strideBytes + round * chunkBytes, weight, k, v, remote.rows, remote.offset, kPacked);
            local.offset += local.rows;
            remote.offset += remote.rows;
        }
    }
    if ASCEND_IS_AIV {
        Comm comm;
        const auto handle = StartGather(comm, t, packed, recv, chunkElements);
        Finish{}.Run(packed, prefixK, prefixV, k, v, local);
        SyncAll<false>();
        FullFront::QueryRotary{}.Run(cos, sin, q, rows);
        for (uint32_t round = 0; round < t.rounds; ++round) {
            if (round > 0) {
                Finish{}.Run(packed + round * chunkBytes, prefixK, prefixV, k, v, local);
            }
            WaitGather(comm, handle, t.rank, round);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kRemoteReady);
            {
                Finish finish;
                finish.Run(recv + peer * strideBytes + round * chunkBytes, prefixK, prefixV, k, v, remote);
            }
            local.writeEdges = 0;
            local.offset += local.rows;
            remote.offset += remote.rows;
        }
        SyncAll<true>();
        comm.Finalize();
    }
}

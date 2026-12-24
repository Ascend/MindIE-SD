// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

namespace MlaKvBsnd {
using namespace AscendC;
using namespace Catlass;

inline constexpr uint32_t kHeads = 20;
inline constexpr uint32_t kHead = 256;
inline constexpr uint32_t kContent = 192;
inline constexpr uint32_t kRope = kHead - kContent;
inline constexpr uint32_t kLatent = 512;
inline constexpr uint32_t kTileM = 128;
inline constexpr uint32_t kWeightRows = kHeads * (kContent + kHead);

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

constexpr uint32_t kKvPanelK = 128;
constexpr uint32_t kKvMicroK = 64;
constexpr uint32_t kResidentN = kContent;
constexpr uint32_t kStreamN = kHead;
constexpr uint32_t kLatentBytes = 2 * kTileM * kKvPanelK * sizeof(bfloat16_t);
constexpr uint32_t kResidentBytes = kLatent * kResidentN * sizeof(bfloat16_t);
constexpr uint32_t kPanelBytes = kTileM * kKvPanelK * sizeof(bfloat16_t);
constexpr uint32_t kValueBytes = kLatent * kStreamN * sizeof(bfloat16_t);
static_assert(kLatentBytes + kResidentBytes + kValueBytes <= Arch::AtlasA2::L1_SIZE);

using KvRow = layout::RowMajor;
using KvCol = layout::ColumnMajor;
using KvAct = Gemm::GemmType<bfloat16_t, KvRow>;
using KvWeight = Gemm::GemmType<bfloat16_t, KvCol>;
using KvMmadBase = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<true>, GemmShape<kTileM, kHead, kKvPanelK>,
    GemmShape<kTileM, kHead, kKvMicroK>, KvAct, KvWeight, KvAct>;

class KvHeadPipeline : public KvMmadBase {
  public:
    __aicore__ inline explicit KvHeadPipeline(Arch::Resource<Arch::AtlasA2> &resource)
        : KvMmadBase(resource), resident_(resource.l1Buf.template GetBufferByByte<bfloat16_t>(kLatentBytes)),
          value_(resource.l1Buf.template GetBufferByByte<bfloat16_t>(kLatentBytes + kResidentBytes)),
          nextA_(resource.l1Buf.template GetBufferByByte<bfloat16_t>(kPanelBytes)) {
        SetFlag<HardEvent::MTE1_MTE2>(kAReady[0]);
        SetFlag<HardEvent::MTE1_MTE2>(kAReady[1]);
    }

    __aicore__ inline ~KvHeadPipeline() {
        WaitFlag<HardEvent::MTE1_MTE2>(kAReady[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(kAReady[1]);
    }

    __aicore__ inline void Project(
        GM_ADDR latent, GM_ADDR weight, GM_ADDR k, GM_ADDR v, uint32_t rows, uint32_t offset, uint32_t inputStride) {
        GlobalTensor<bfloat16_t> a, w, key, value;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(latent));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        key.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
        const KvRow input{rows, kLatent, inputStride};
        const KvCol weights{kLatent, kContent + kHead};
        for (uint32_t head = GetBlockIdx(); head < kHeads; head += GetBlockNum()) {
            // Only reduced-core launches reuse the resident L1 weight across heads.
            if (head >= GetBlockNum()) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            }
            const auto headWeight = w[static_cast<uint64_t>(head) * (kContent + kHead) * kLatent];
            EnsureResident(headWeight, weights, head);
            const auto aLayout = LayoutAInL1::MakeLayout<bfloat16_t>(kTileM, kKvPanelK);
            uint32_t firstBank = 0;
            LoadA(a, input, aLayout, Min(kTileM, rows), 0, firstBank);
            for (uint32_t row = 0; row < rows; row += kTileM) {
                const uint64_t out = ((static_cast<uint64_t>(offset) + row) * kHeads + head) * kHead;
                const uint32_t next = row + kTileM;
                const uint32_t nextRows = next < rows ? Min(kTileM, rows - next) : 0;
                const auto current = a[static_cast<uint64_t>(row) * inputStride];
                const auto nextTile = nextRows ? a[static_cast<uint64_t>(next) * inputStride] : current;
                RunTile(current, input, key[out], value[out], Min(kTileM, rows - row), firstBank, nextTile, nextRows);
                firstBank ^= 1U;
            }
        }
        // Drain the last L0C writeback before handing off the output.
        SetFlag<HardEvent::FIX_S>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    }

  private:
    static constexpr auto kResidentReady = EVENT_ID7;
    static constexpr auto kValueReady = EVENT_ID6;
    static constexpr int32_t kAReady[] = {EVENT_ID4, EVENT_ID5};

    __aicore__ inline void EnsureResident(const GlobalTensor<bfloat16_t> &weight, const KvCol &layout, uint32_t head) {
        if (residentHead_ == head) {
            return;
        }
        const auto residentLayout = LayoutBInL1::MakeLayout<bfloat16_t>(kLatent, kResidentN);
        copyGmToL1B(resident_, weight, residentLayout, layout.GetTileLayout(MakeCoord(kLatent, kResidentN)));
        SetFlag<HardEvent::MTE2_MTE1>(kResidentReady);
        residentPending_ = true;
        residentHead_ = head;
        const auto valueLayout = LayoutBInL1::MakeLayout<bfloat16_t>(kLatent, kStreamN);
        copyGmToL1B(value_, weight[static_cast<uint64_t>(kContent) * kLatent], valueLayout,
            layout.GetTileLayout(MakeCoord(kLatent, kStreamN)));
        SetFlag<HardEvent::MTE2_MTE1>(kValueReady);
        valuePending_ = true;
    }

    __aicore__ inline void RunTile(const GlobalTensor<bfloat16_t> &input, const KvRow &inputLayout,
        const GlobalTensor<bfloat16_t> &key, const GlobalTensor<bfloat16_t> &value, uint32_t rows, uint32_t firstBank,
        const GlobalTensor<bfloat16_t> &nextTile, uint32_t nextRows) {
        const uint32_t tileRows = RoundUp<L1AAlignHelper::M_ALIGNED>(rows);
        if (valuePending_) {
            WaitFlag<HardEvent::MTE2_MTE1>(kValueReady);
            valuePending_ = false;
        }
        ProjectWeight<kStreamN>(input, inputLayout, value_, rows, tileRows, firstBank);
        Store<kStreamN>(value, rows, tileRows);
        if (residentPending_) {
            WaitFlag<HardEvent::MTE2_MTE1>(kResidentReady);
            residentPending_ = false;
        }
        ProjectResident(input, inputLayout, resident_, rows, tileRows, firstBank, nextTile, nextRows);
        Store<kResidentN>(key, rows, tileRows);
    }

    __aicore__ inline LocalTensor<bfloat16_t> ASlot(uint32_t slot) { return slot == 0 ? l1ATensorList[0] : nextA_; }

    __aicore__ inline void LoadA(const GlobalTensor<bfloat16_t> &input, const KvRow &inputLayout,
        const LayoutAInL1 &aLayout, uint32_t rows, uint32_t panel, uint32_t slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(kAReady[slot]);
        copyGmToL1A(ASlot(slot), input[panel], aLayout, inputLayout.GetTileLayout(MakeCoord(rows, kKvPanelK)));
        SetFlag<HardEvent::MTE2_MTE1>(kAReady[slot]);
    }

    template <uint32_t Width>
    __aicore__ inline void ProjectWeight(const GlobalTensor<bfloat16_t> &input, const KvRow &inputLayout,
        const LocalTensor<bfloat16_t> &weight, uint32_t rows, uint32_t tileRows, uint32_t firstBank) {
        const auto aLayout = LayoutAInL1::MakeLayout<bfloat16_t>(kTileM, kKvPanelK);
        const auto bLayout = LayoutBInL1::MakeLayout<bfloat16_t>(kLatent, Width);
        for (uint32_t panel = 0; panel < kLatent; panel += kKvPanelK) {
            const uint32_t slot = ((panel / kKvPanelK) & 1U) ^ firstBank;
            if (panel + kKvPanelK < kLatent) {
                LoadA(input, inputLayout, aLayout, rows, panel + kKvPanelK, slot ^ 1U);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(kAReady[slot]);
            Compute<Width>(aLayout, bLayout, tileRows, panel, slot, weight, panel == 0, panel + kKvPanelK == kLatent);
        }
    }

    template <uint32_t Width>
    __aicore__ inline void Store(const GlobalTensor<bfloat16_t> &dst, uint32_t rows, uint32_t tileRows) {
        const auto cLayout = LayoutCInL0::MakeLayoutInL0C(MakeCoord(tileRows, Width));
        copyL0CToGm(dst, l0CTensor, KvRow{rows, Width, kHeads * kHead}, cLayout, 0b11);
    }

    __aicore__ inline void ProjectResident(const GlobalTensor<bfloat16_t> &input, const KvRow &inputLayout,
        const LocalTensor<bfloat16_t> &weight, uint32_t rows, uint32_t tileRows, uint32_t firstBank,
        const GlobalTensor<bfloat16_t> &nextTile, uint32_t nextRows) {
        const auto aLayout = LayoutAInL1::MakeLayout<bfloat16_t>(kTileM, kKvPanelK);
        const auto bLayout = LayoutBInL1::MakeLayout<bfloat16_t>(kLatent, kResidentN);
        constexpr uint32_t panels = kLatent / kKvPanelK;
        // The forward V pass left panels 2 and 3 in the two L1 banks.
        WaitFlag<HardEvent::MTE1_MTE2>(kAReady[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(kAReady[1]);
        for (uint32_t step = 0; step < panels; ++step) {
            const uint32_t panel = panels - 1 - step;
            const uint32_t slot = (panel & 1U) ^ firstBank;
            if (step > 0 && panel > 0) {
                LoadA(input, inputLayout, aLayout, rows, (panel - 1) * kKvPanelK, slot ^ 1U);
            } else if (panel == 0 && nextRows) {
                // Seed the next forward pass in the bank no longer used by this reverse pass.
                LoadA(nextTile, inputLayout, aLayout, nextRows, 0, slot ^ 1U);
            }
            if (step >= 2) {
                WaitFlag<HardEvent::MTE2_MTE1>(kAReady[slot]);
            }
            Compute<kResidentN>(
                aLayout, bLayout, tileRows, panel * kKvPanelK, slot, weight, step == 0, step + 1 == panels);
        }
    }

    template <uint32_t Width>
    __aicore__ inline void Compute(const LayoutAInL1 &aLayout, const LayoutBInL1 &bLayout, uint32_t rows,
        uint32_t reduction, uint32_t slot, const LocalTensor<bfloat16_t> &b, bool first, bool last) {
        const auto aMicro = LayoutAInL0::MakeLayout<bfloat16_t>(rows, kKvMicroK);
        const auto bMicro = LayoutBInL0::MakeLayout<bfloat16_t>(kKvMicroK, Width);
        for (uint32_t offset = 0; offset < kKvPanelK; offset += kKvMicroK) {
            const auto l0a = l0ATensorList[l0AListId];
            const auto l0b = l0BTensorList[l0BListId];
            const uint32_t k = reduction + offset;
            WaitFlag<HardEvent::M_MTE1>(l0AEventList[l0AListId]);
            copyL1ToL0A(l0a, ASlot(slot)[aLayout.GetOffset(MakeCoord(uint32_t{0}, offset))], aMicro, aLayout);
            WaitFlag<HardEvent::M_MTE1>(l0BEventList[l0BListId]);
            copyL1ToL0B(l0b, b[bLayout.GetOffset(MakeCoord(k, uint32_t{0}))], bMicro, bLayout);
            if (offset + kKvMicroK == kKvPanelK) {
                SetFlag<HardEvent::MTE1_MTE2>(kAReady[slot]);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            const uint8_t unitFlag = last && offset + kKvMicroK == kKvPanelK ? 0b11 : 0b10;
            tileMmad(l0CTensor, l0a, l0b, rows, Width, kKvMicroK, first && offset == 0, unitFlag);
            SetFlag<HardEvent::M_MTE1>(l0BEventList[l0BListId]);
            SetFlag<HardEvent::M_MTE1>(l0AEventList[l0AListId]);
            l0AListId = (l0AListId + 1) % STAGES;
            l0BListId = (l0BListId + 1) % STAGES;
        }
    }

    LocalTensor<bfloat16_t> resident_;
    LocalTensor<bfloat16_t> value_;
    LocalTensor<bfloat16_t> nextA_;
    bool valuePending_ = false;
    uint32_t residentHead_ = kHeads;
    bool residentPending_ = false;
};

} // namespace MlaKvBsnd

// SPDX-License-Identifier: Apache-2.0
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "pytorch_npu_helper.h"

// torch_npu bundles hccl.h without this CANN 9.3 lookup API.
extern "C" HcclResult HcclCommGetHandleWithName(const char *commName, HcclComm *comm);

namespace {
constexpr std::string_view kMlaPrologNoAbsorbMc2 = "aclnnMlaPrologNoAbsorbMc2";

std::tuple<at::Tensor, at::Tensor, at::Tensor> MlaPrologNoAbsorbMc2(const at::Tensor &hidden, const at::Tensor &wa,
    const at::Tensor &cos, const at::Tensor &sin, const at::Tensor &gammaKv, const at::Tensor &wb, const at::Tensor &pk,
    const at::Tensor &pv, const at::Tensor &wqa, const at::Tensor &wqb, const at::Tensor &gammaQ, std::string group,
    int64_t rank, bool joint) {
    TORCH_CHECK(!group.empty() && (rank == 0 || rank == 1), "Expected a two-rank HCCL group");
    const c10::DeviceGuard guard(hidden.device());
    HcclComm comm = nullptr;
    const auto lookup = HcclCommGetHandleWithName(group.c_str(), &comm);
    TORCH_CHECK(lookup == HCCL_SUCCESS && comm != nullptr, "HcclCommGetHandleWithName failed, status=", lookup);
    uint32_t size = 0;
    uint32_t localRank = 0;
    const auto sizeStatus = HcclGetRankSize(comm, &size);
    TORCH_CHECK(sizeStatus == HCCL_SUCCESS, "HcclGetRankSize failed, status=", sizeStatus);
    TORCH_CHECK(size == 2, "Expected HCCL group size 2, got ", size);
    const auto rankStatus = HcclGetRankId(comm, &localRank);
    TORCH_CHECK(rankStatus == HCCL_SUCCESS, "HcclGetRankId failed, status=", rankStatus);
    TORCH_CHECK(localRank == rank, "HCCL group rank mismatch, expected ", localRank, ", got ", rank);
    TORCH_CHECK(hidden.dim() == 2 && pk.dim() == 3, "Expected rank-2 hidden states and a rank-3 prefix");
    const auto check = [&](const at::Tensor &input, at::ScalarType dtype, const char *name) {
        TORCH_CHECK(input.scalar_type() == dtype, name, " must have dtype ", dtype, ", got ", input.scalar_type());
        TORCH_CHECK(input.device() == hidden.device() && input.is_contiguous() &&
                at_npu::native::get_npu_format(input) == ACL_FORMAT_ND,
            name, " must be contiguous ND on the hidden state device");
    };
    check(hidden, at::kBFloat16, "hidden");
    check(wa, at::kBFloat16, "weight_kv_a");
    check(cos, at::kFloat, "cos");
    check(sin, at::kFloat, "sin");
    check(gammaKv, at::kBFloat16, "gamma_kv");
    check(wb, at::kBFloat16, "weight_kv_b");
    check(pk, at::kBFloat16, "prefix_k");
    check(pv, at::kBFloat16, "prefix_v");
    check(wqa, at::kBFloat16, "weight_q_a");
    check(wqb, at::kBFloat16, "weight_q_b");
    check(gammaQ, at::kBFloat16, "gamma_q");
    const auto rows = hidden.size(0);
    const auto prefix = pk.size(0);
    TORCH_CHECK(prefix > 0 && prefix <= 1024, "Unsupported prefix length");
    const auto local = rows - (joint ? (prefix + 1) / 2 : 0);
    TORCH_CHECK(local > 0 && local <= 8192, "Unsupported sequence lengths");
    const auto allocate = [&](int64_t n) {
        return at_npu::native::empty_with_format({n * 20 * 256}, hidden.options(), ACL_FORMAT_ND).view({1, n, 20, 256});
    };
    auto q = allocate(rows);
    auto k = allocate(prefix + 2 * local);
    auto v = allocate(prefix + 2 * local);
    // The device ABI encodes joint vs cached and the number of waves in one attribute.
    int64_t rounds = joint ? (rows % 2 ? 0 : -2) : (rows % 2 ? 1 : 2);
    char *groupName = group.data();
    EXEC_NPU_CMD<kMlaPrologNoAbsorbMc2>(
        hidden, wa, cos, sin, gammaKv, wb, pk, pv, wqa, wqb, gammaQ, groupName, rank, rounds, k, v, q);
    return std::make_tuple(q, k, v);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(mindiesd, m) {
    m.def("mla_prolog_no_absorb_mc2(Tensor hidden, Tensor wa, Tensor cos, Tensor sin, Tensor gamma_kv, "
          "Tensor wb, Tensor pk, Tensor pv, Tensor wqa, Tensor wqb, Tensor gamma_q, "
          "str group, int rank, bool joint) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(mindiesd, PrivateUse1, m) { m.impl("mla_prolog_no_absorb_mc2", &MlaPrologNoAbsorbMc2); }

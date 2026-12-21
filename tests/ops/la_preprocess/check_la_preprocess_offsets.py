# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run the large GM offset regressions separately from the small NPU suite."""

import pytest
import torch

import mindiesd  # noqa: F401
from tests.ops.device_support import init_test_device, require_support
from tests.ops.la_preprocess.workload import Case, check_outputs, run_operator


def check_offsets(device, batch, length):
    case = Case(batch, length, 1, 1, 64, 256, 256, "bf16", "fp16", "markers")
    print(f"Checking {case.name}", flush=True)
    query, key, value = (torch.empty(shape, dtype=torch.bfloat16, device=device) for shape in case.shapes)
    key.zero_()
    value.zero_()

    # Each 4096-token block has a distinct, exactly representable value across all batches.
    # A wrapped read at token 262144 would return marker 1 instead of 65.
    block = 4096
    padded = length + (-length % case.align)
    expected = torch.zeros((batch, padded), dtype=torch.float16, device="cpu")
    marker = 0
    for b in range(batch):
        for start in range(0, length, block):
            marker += 1
            end = min(start + block, length)
            query[b, start:end].fill_(marker)
            expected[b, start:end].fill_(marker)

    outputs = run_operator(case, (query, key, value))
    check_outputs(case, outputs, device)
    # Compare one head at a time, including the sign bit of every padding zero.
    for b in range(batch):
        bits = expected[b].view(torch.int16).unsqueeze(1).expand(-1, case.dim)
        for head in range(case.heads):
            actual = outputs[0][b, head].cpu().view(torch.int16)
            if not torch.equal(actual, bits):
                raise AssertionError(f"{case.name}: Q mismatch at batch={b}, head={head}")
    print(f"PASS {case.name}", flush=True)


def check_head_stride(device):
    # At D=256 the last representable aligned length has a byte gap of 2**32 - 512.
    limit = 8388608
    case = Case(1, limit, 1, 1, 2, 256, 256, "fp16", "fp16", "markers")
    print(f"Checking {case.name} and Q/K/V stride overflow", flush=True)
    large = torch.empty((1, limit + 1, 2, 256), dtype=torch.float16, device=device)
    short = torch.zeros((1, 1, 2, 256), dtype=torch.float16, device=device)
    # Fill and compare in chunks so the test helpers never process 2**32 elements at once.
    markers = torch.tensor([[1.0], [2.0]], dtype=torch.float16, device=device)
    for chunk in large.split(65536, dim=1):
        chunk.copy_(markers)
    query = large[:, :limit]
    outputs = run_operator(case, (query, short, short))
    check_outputs(case, outputs, device)
    for head in range(case.heads):
        for chunk in outputs[0][0, head].split(65536):
            if not torch.all(chunk == head + 1).item():
                raise AssertionError(f"Incorrect output at the stride limit for head {head}")
    del outputs
    print("PASS two heads at the stride limit", flush=True)

    # The same input exceeds the limit only after padding to a multiple of 257.
    with pytest.raises(RuntimeError, match="aclnnLaPreprocess"):
        torch.ops.mindiesd.la_preprocess(query, short, short, 257)
    print("PASS stride overflow after padding rejected", flush=True)

    # One more token rounds up to 8388864. Check each sequence independently.
    for index, name in enumerate("QKV"):
        inputs = [short, short, short]
        inputs[index] = large
        with pytest.raises(RuntimeError, match="aclnnLaPreprocess"):
            torch.ops.mindiesd.la_preprocess(*inputs, case.align)
        print(f"PASS {name} stride overflow rejected", flush=True)


if __name__ == "__main__":
    npu = init_test_device()
    require_support("la_preprocess")
    check_offsets(npu, 1, 262400)  # BSND token 262144 starts at element 2**32.
    check_offsets(npu, 1, 266497)  # BNSD head 63 starts beyond 2**32 and needs padding.
    check_offsets(npu, 3, 131073)  # Both batch strides put batch index 2 beyond 2**32.
    check_head_stride(npu)

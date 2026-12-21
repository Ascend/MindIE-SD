# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run one LaPreprocess kernel. Warm-up and replay belong to msprof op."""

from tests.ops.la_preprocess.cases import parse
from tests.ops.la_preprocess.runner import select_device
from tests.ops.la_preprocess.workload import log_inputs, make_inputs, run_operator


def main():
    _, _, cases, devices = parse("profile")
    case = cases[0]
    inputs = make_inputs(case)
    device = select_device(devices[0])
    import torch

    resident = tuple(x.to(device) for x in inputs)
    log_inputs(case, resident)
    torch.npu.synchronize()
    outputs = run_operator(case, resident)
    torch.npu.synchronize()
    return outputs


if __name__ == "__main__":
    main()

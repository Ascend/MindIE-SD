# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Load only the private Python package in CPU jobs without Ascend extensions."""

import importlib.util
import sys
from pathlib import Path

import torch

# Load the private package without importing native extensions from mindiesd.__init__.
ROOT = Path(__file__).resolve().parents[3] / "mindiesd" / "_parallel"
SPEC = importlib.util.spec_from_file_location(
    "private_parallel_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
pkg = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pkg
SPEC.loader.exec_module(pkg)


def make_inputs(rank, step):
    rng = torch.Generator().manual_seed(1000 * step + rank)
    return tuple(torch.randint(-32, 32, (1, 3, 56, 128), generator=rng).bfloat16() for _ in range(3))

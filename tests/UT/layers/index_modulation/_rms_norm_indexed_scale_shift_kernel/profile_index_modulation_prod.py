#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility entry for the Triton validation driver."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    driver = Path(__file__).resolve().parents[5] / "tests/ops/eagle_rms_norm_indexed_scale_shift" / Path(__file__).name
    sys.argv[1:1] = ["--backend", "triton"]
    runpy.run_path(str(driver), run_name="__main__")

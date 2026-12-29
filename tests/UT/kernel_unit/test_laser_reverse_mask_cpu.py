# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

"""Exercise the actual reverse-mask helper without a device compiler."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform == "win32", reason="Requires GCC with Linux UBSan runtime")
def test_reverse_mask_all_lane_counts(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("GCC is required for the host-side helper regression")
    root = Path(__file__).resolve().parents[3]
    header = root / "csrc/ops/laser_attention/op_kernel/VectorForward.h"
    source = header.read_text(encoding="utf-8")
    start = source.index("    __aicore__ __inline__ void __set_reverse_mask")
    end = source.index("\n    __aicore__ inline void Run", start)
    helper = source[start:end].replace("__aicore__", "").replace("__inline__", "")
    preamble = """
#include <cassert>
#include <cstdint>
constexpr int MASK_BASE = 128;
constexpr int MASK_HALF_BASE = 64;
uint64_t actualHigh, actualLow;
void set_vector_mask(uint64_t high, uint64_t low) {
    actualHigh = high;
    actualLow = low;
}
"""
    reference = """
int main() {
    for (int length = 0; length <= 128; ++length) {
        __set_reverse_mask(length);
        uint64_t expectedHigh = 0, expectedLow = 0;
        for (int lane = 0; lane < 128; ++lane) {
            // At 128 the existing helper resets the mask to all lanes.
            if (length == 128 || lane >= length) {
                if (lane < 64) expectedLow |= uint64_t(1) << lane;
                else expectedHigh |= uint64_t(1) << (lane - 64);
            }
        }
        assert(actualHigh == expectedHigh && actualLow == expectedLow);
    }
}
"""
    unit = tmp_path / "reverse_mask.cpp"
    binary = tmp_path / "reverse_mask"
    unit.write_text(preamble + helper + reference, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=undefined",
            str(unit),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)

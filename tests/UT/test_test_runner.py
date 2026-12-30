# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2. See LICENSE for details.

"""Test that a pytest collection error fails the run."""

from tests.scripts import run_suites


def test_collection_failure_propagates(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "UT").mkdir()
    test_file = root / "UT/test_missing_dependency.py"
    test_file.touch()
    monkeypatch.setattr(run_suites, "TESTS", root)
    monkeypatch.setenv("MINDIE_TEST_RESULTS", str(root / "results"))
    calls = []

    def failed_collection(command, **kwargs):
        calls.append((command, kwargs))
        return 2 if "pytest" in command else 0

    monkeypatch.setattr(run_suites.subprocess, "call", failed_collection)
    assert run_suites.main(["--cpu_only", str(test_file)]) == 2
    assert str(test_file) in calls[0][0]
    assert calls[0][1]["env"]["MINDIE_TEST_MODE"] == "CPU"


def test_incremental_selection_after_suite_migration():
    from tests.incremental_test_finder import TestMapper

    mapper = TestMapper(str(run_suites.ROOT))
    preprocess = "tests/ops/la_preprocess/test_la_preprocess.py"
    cases = {
        "mindiesd/layers/channel_rms_norm_act.py": "tests/UT/layers/test_channel_rms_norm_act.py",
        "examples/minimax-h3/merge_flashgen_lora.py": "tests/UT/examples/test_minimax_h3_merge.py",
        "mindiesd/layers/_custom_ops.py": preprocess,
        "mindiesd/layers/flash_attn/ascend_laser_preprocess.py": preprocess,
    }
    for source, expected in cases.items():
        assert expected in mapper._map_to_tests(source)
    assert set(mapper._map_to_tests("mindiesd/layers/flash_attn/vsa_tile_attention.py")) == {
        "tests/UT/layers/flash_attn/test_vsa_attention.py",
        "tests/UT/experiments/test_vsa_shared_backend.py",
        "tests/ops/vsa_layout/test_vsa_layout.py",
    }
    la_tests = {"tests/ops/plugin/test_la.py", preprocess}
    assert la_tests.issubset(mapper._map_to_tests("csrc/plugin/la.cpp"))
    for source in ("csrc/plugin/layernorm.cpp", "csrc/plugin/frequency_regulator.cpp"):
        assert la_tests.isdisjoint(mapper._map_to_tests(source))
    assert {"tests/UT/layers/test_rmsnorm.py", "tests/ops/layers/test_rmsnorm.py"} <= set(
        mapper._map_to_tests("mindiesd/layers/norm.py")
    )

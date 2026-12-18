#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline tests. No devices, network requests or cloud credentials required."""

import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import release_pipeline
from check_release_wheel import inspect_wheel, verify_install
from release_plan import (
    CANN_BY_IMAGE,
    FLEX,
    wheel_tag,
    PLUGIN,
    RELEASE_IMAGE,
    SOCS,
    TORCH,
    UPSTREAM,
    check_plan,
    identity,
    release_version,
    resolve_sha,
)


PLATFORM = "cp312-cp312-manylinux_2_35_aarch64"


class PrepareTest(unittest.TestCase):
    def test_checkout_requires_absolute_git_path(self):
        env = {"ATOMGIT_RUN_ID": "run-5", "ATOMGIT_SHA": "a" * 40}
        for path in (None, "local/git"):
            with (
                self.subTest(path=path),
                patch.dict(os.environ, env, clear=True),
                patch("shutil.which", return_value=path),
                patch("release_plan.subprocess.check_output", return_value="a" * 40) as invoke,
                self.assertRaisesRegex(ValueError, "absolute path"),
            ):
                identity()
            invoke.assert_not_called()

    def test_identity_only_needs_run_id_and_checked_out_sha(self):
        env = {"ATOMGIT_RUN_ID": "run-5", "ATOMGIT_SHA": "a" * 40}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("release_plan.subprocess.check_output", return_value="a" * 40),
        ):
            first = identity()
            self.assertEqual(first, {"run_id": "run-5", "workflow_sha": "a" * 40})
            os.environ.update(ATOMGIT_RUN_NUMBER="5", ATOMGIT_RUN_ATTEMPT="2")
            self.assertEqual(identity(), first)

    def test_identity_rejects_invalid_run_or_checkout(self):
        for run, sha in [("", "a" * 40), ("../other", "a" * 40), ("123", ""), ("123", "b" * 40)]:
            with (
                self.subTest(run=run, sha=sha),
                patch.dict(os.environ, {"ATOMGIT_RUN_ID": run, "ATOMGIT_SHA": sha}, clear=True),
                patch("release_plan.subprocess.check_output", return_value="a" * 40),
                self.assertRaises(ValueError),
            ):
                identity()

    def test_release_jobs_use_nightly_a5_image(self):
        workflow = Path(__file__).resolve().parents[1] / "workflows/manual-wheel-release.yml"
        lines = [line.strip() for line in workflow.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            RELEASE_IMAGE,
            "swr.cn-north-4.myhuaweicloud.com/images_sync/vllm-omni:nightly-20261125-574fb73-a5",
        )
        self.assertEqual(CANN_BY_IMAGE[RELEASE_IMAGE], "9.3.0")
        self.assertIn(f"RELEASE_IMAGE: {RELEASE_IMAGE}", lines)
        images = [line.removeprefix("image: ") for line in lines if line.startswith("image: ")]
        self.assertEqual(images, [RELEASE_IMAGE] * 9)

    def test_frozen_head_short_full(self):
        a, b = "abc01234" + "a" * 32, "b" * 40
        for value, expected in (("", a), ("ABC01234", a), (b, b)):
            self.assertEqual(resolve_sha(value, [a, b]), expected)

    def test_unknown_ambiguous_ref(self):
        history = ["abc01234" + x * 32 for x in "ab"]
        for value in ("dev", "abc01234", "0" * 40, "01234567;id"):
            with self.assertRaises(ValueError):
                resolve_sha(value, history)

    def test_patch_only_from_live_stable(self):
        releases = {
            "3.2.9": [{}],
            "3.3.4": [{}],
            "3.3.5.dev1": [{}],
            "4.0.0rc1": [{}],
            "4.1.0": [],
            "5.0.0": [{"yanked": True}],
        }
        self.assertEqual(release_version("", releases), "3.3.5")
        self.assertEqual(release_version("4.0.0", {}), "4.0.0")
        for version in ("", "3.3.5.dev1", "3.3.5+local", "3.03.1", "allow"):
            with self.assertRaises(ValueError):
                release_version(version, {})


class FlexSourceTest(unittest.TestCase):
    def setUp(self):
        self.src = Path("source")
        self.fetch = Mock()
        packager = {
            "source_archive": self.fetch,
            "SDIST_SHA256": hashlib.sha256(b"pinned").hexdigest(),
        }
        loader = patch("release_pipeline.runpy.run_path", return_value=packager)
        loader.start()
        self.addCleanup(loader.stop)

    def test_a5_stages_once_cpu_reuses_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fetch.return_value = root / "upstream.tar.gz"
            self.fetch.return_value.write_bytes(b"pinned")
            parts = root / "parts"
            parts.mkdir()
            with patch.object(release_pipeline, "PARTS", parts):
                staged = release_pipeline.flex_source(self.src, stage=True)
                self.assertEqual(staged.parent, parts)
                self.fetch.return_value.unlink()
                self.assertEqual(release_pipeline.flex_source(self.src), staged)
                self.assertEqual(staged.read_bytes(), b"pinned")
        self.fetch.assert_called_once_with()

    def test_missing_archive_does_not_trigger_cpu_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(release_pipeline, "PARTS", Path(tmp)):
            with self.assertRaisesRegex(ValueError, "Missing Flex sdist"):
                release_pipeline.flex_source(self.src)
        self.fetch.assert_not_called()

    def test_bad_transfer_stops_before_compilation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(release_pipeline, "PARTS", Path(tmp)),
            patch.object(release_pipeline, "BUNDLE", Path(tmp) / "bundle"),
            patch.object(release_pipeline, "environment") as environment,
        ):
            (Path(tmp) / "flash_attn_npu.tar.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                release_pipeline.build_and_repair(self.src, [], PLATFORM)
        self.fetch.assert_not_called()
        environment.assert_not_called()

    def test_wrong_a5_archive_prevents_flex_compilation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(release_pipeline, "PARTS", Path(tmp)),
            patch.object(release_pipeline, "environment") as environment,
        ):
            self.fetch.return_value = Path(tmp) / "upstream.tar.gz"
            self.fetch.return_value.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                release_pipeline.flex(self.src, {})
        environment.assert_not_called()


class InstalledWheelTest(unittest.TestCase):
    def test_wheel_sets_operator_path_before_device_probe(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, {"torch": Mock()}),
            patch.dict(os.environ, ASCEND_CUSTOM_OPP_PATH=""),
            patch("check_release_wheel.metadata.version", return_value="3.3.5"),
            patch("check_release_wheel.check_environment", side_effect=RuntimeError("probe")) as probe,
        ):
            sys.modules.pop("mindiesd", None)
            root = Path(tmp).resolve()
            package = root / "mindiesd"
            package.mkdir()
            (package / "__init__.py").write_text('import os\nos.environ["ASCEND_CUSTOM_OPP_PATH"] = "loaded"\n')
            with self.assertRaisesRegex(RuntimeError, "probe"):
                verify_install(root, "torch27", "3.3.5")
            probe.assert_called_once_with("torch27", True)
            self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"], "loaded")


class StructureTest(unittest.TestCase):
    """In-memory build inputs use the selector layout from package_flash_attn.py."""

    PYTHON_VERSION = "3.12.13"

    def setUp(self):
        temp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp)
        self.wheel = temp / f"mindiesd-3.3.5-{PLATFORM}.whl"
        self.files = {f"mindiesd/plugin/{v}/{PLUGIN}": b"plugin" for v in TORCH}
        self.files["mindiesd/ops/vendors/vendor/lib.so"] = b"op"
        self.kernel = "mindiesd/ops/vendors/vendor/op_impl/ai_core/tbe/kernel"
        for soc in SOCS:
            self.files[f"{self.kernel}/{soc}/test.o"] = b"kernel"
            self.files[f"{self.kernel}/config/{soc}/binary_info_config.json"] = b"{}"
        self.files["mindiesd-3.3.5.dist-info/METADATA"] = (
            b"Name: mindiesd\nVersion: 3.3.5\nRequires-Dist: ascend-catlass-dsl==2.2.0\n"
        )
        self.files["mindiesd-3.3.5.dist-info/WHEEL"] = f"Root-Is-Purelib: false\nTag: {PLATFORM}\n".encode()
        entries = []
        for variant in FLEX:
            selector = [self.PYTHON_VERSION, *TORCH[variant], "2.2.0", "toolchain"]
            key = hashlib.sha256(json.dumps(selector).encode()).hexdigest()[:24]
            entries.append({"id": key, "selector": selector, "dtypes": ["torch.bfloat16", "torch.float16"]})
            self.files[f"mindiesd/_block_causal_seed/{key}/origin.json"] = b"{}"
            self.files[f"mindiesd/plugin/{variant}/flash_attn/flash_attn_npu_4/__init__.py"] = b""
        self.files["mindiesd/_block_causal_seed/variants.json"] = json.dumps(entries).encode()

    def build(self, corrupt=False):
        with ZipFile(self.wheel, "w") as archive:
            records = []
            for path, data in self.files.items():
                archive.writestr(path, data)
                value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                records.append(f"{path},sha256={value},{len(data)}")
            if corrupt:
                records[0] += "0"
            name = "mindiesd-3.3.5.dist-info/RECORD"
            archive.writestr(name, "\n".join(records + [name + ",,"]))

    def test_x86_wheel_requires_matching_tag(self):
        tag = wheel_tag("x86_64")
        self.assertEqual(tag, "cp312-cp312-manylinux_2_35_x86_64")
        self.wheel = self.wheel.with_name(self.wheel.name.replace(PLATFORM, tag))
        self.build()
        with self.assertRaisesRegex(ValueError, "WHEEL"):
            inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, tag)
        key = "mindiesd-3.3.5.dist-info/WHEEL"
        self.files[key] = self.files[key].replace(PLATFORM.encode(), tag.encode())
        self.build()
        inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, tag)

    def test_complete_matrix_and_python_version(self):
        self.build()
        inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, PLATFORM)
        with self.assertRaisesRegex(ValueError, "Flex matrix"):
            inspect_wheel(self.wheel, "3.3.5", "3.12.16", PLATFORM)

    def test_no_partial_matrix(self):
        for path in (
            f"mindiesd/plugin/torch213/{PLUGIN}",
            "mindiesd/_block_causal_seed/variants.json",
            f"{self.kernel}/ascend910/test.o",
            f"{self.kernel}/config/ascend950/binary_info_config.json",
        ):
            data = self.files.pop(path)
            self.build()
            with self.assertRaises(ValueError):
                inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, PLATFORM)
            self.files[path] = data

    def test_flex_requires_pinned_catlass_dependency(self):
        key = "mindiesd-3.3.5.dist-info/METADATA"
        header = self.files[key].split(b"Requires-Dist")[0]
        for requirement in (b"", b"Requires-Dist: ascend-catlass-dsl>=2.2.0\n"):
            self.files[key] = header + requirement
            self.build()
            with self.assertRaisesRegex(ValueError, "CATLASS"):
                inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, PLATFORM)

    def test_record_mismatch(self):
        self.build(corrupt=True)
        with self.assertRaisesRegex(ValueError, "RECORD"):
            inspect_wheel(self.wheel, "3.3.5", self.PYTHON_VERSION, PLATFORM)


class TransferTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.wheel = self.root / f"mindiesd-3.3.5-{PLATFORM}.whl"
        self.wheel.write_bytes(b"offline fixture")
        self.run_info = {"run_id": "123", "workflow_sha": "a" * 40}
        self.plan = dict(
            self.run_info,
            python="3.12.13",
            source_sha="b" * 40,
            version="3.3.5",
            mode="multi_torch",
            source=UPSTREAM,
            socs=SOCS,
            tag=PLATFORM,
            image=RELEASE_IMAGE,
            cann="9.3.0",
            catlass="2.2.0",
            wheel=self.wheel.name,
            sha256=hashlib.sha256(self.wheel.read_bytes()).hexdigest(),
            matrix=TORCH,
            flex=FLEX,
        )
        self.checksums = self.root / "SHA256SUMS"
        self.checksums.write_text(f"{self.plan['sha256']}  {self.wheel.name}\n")

    def test_plan_is_bound_to_workflow_and_run(self):
        check_plan(self.plan, self.run_info, "aarch64")
        with self.assertRaises(ValueError):
            check_plan(self.plan, self.run_info, "x86_64")
        for key, value in (("run_id", "124"), ("workflow_sha", "f" * 40)):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Different workflow run"):
                check_plan(self.plan, {**self.run_info, key: value}, "aarch64")

    def test_plan_rejects_incompatible_profile(self):
        for field, value in [("mode", "fixed"), ("matrix", {}), ("flex", []), ("cann", "9.2.0"), ("socs", [])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_plan({**self.plan, field: value}, self.run_info, "aarch64")

    def test_checksum_list_is_checked_before_install(self):
        self.checksums.write_text("wrong\n")
        with (
            patch.object(release_pipeline, "BUNDLE", self.root),
            patch.object(release_pipeline, "inspect_wheel", side_effect=AssertionError("Inspecting unverified wheel")),
            patch.object(release_pipeline, "environment") as install,
            self.assertRaisesRegex(ValueError, "checksum list"),
        ):
            release_pipeline.validate(self.root, self.plan)
        install.assert_not_called()

    def test_success_report_matches_the_tested_wheel(self):
        with (
            patch.object(release_pipeline, "BUNDLE", self.root),
            patch.object(release_pipeline, "inspect_wheel"),
            patch.object(release_pipeline, "environment", return_value=nullcontext(("python", {}, self.root))),
            patch.object(release_pipeline, "pip") as install,
            patch.object(release_pipeline, "run") as run,
            patch.object(release_pipeline, "identity", return_value=self.run_info),
        ):
            release_pipeline.validate(self.root, self.plan)
        report = json.loads((self.root / "test-report.json").read_text())
        self.assertEqual(install.call_count, len(TORCH))
        self.assertEqual(run.call_count, len(TORCH) + len(FLEX))
        self.assertEqual(report["passed"], list(TORCH))
        self.assertEqual(report["spans_passed"], FLEX)
        for field in ("run_id", "workflow_sha", "source_sha", "sha256"):
            self.assertEqual(report[field], self.plan[field])

    def test_validate_refuses_changed_artifact_before_install(self):
        self.wheel.write_bytes(b"changed during artifact transfer")
        with (
            patch.object(release_pipeline, "BUNDLE", self.root),
            patch.object(release_pipeline, "environment") as install,
            self.assertRaisesRegex(ValueError, "Wheel transfer mismatch"),
        ):
            release_pipeline.validate(self.root, self.plan)
        install.assert_not_called()

    def test_package_refuses_one_missing_flex_target(self):
        for variant in FLEX[:-1]:
            target = self.root / "spans" / variant
            target.mkdir(parents=True)
            (target / "target.json").write_text("{}")
        with (
            patch.object(release_pipeline, "PARTS", self.root),
            patch.object(release_pipeline, "BUNDLE", self.root / "output"),
            self.assertRaisesRegex(ValueError, "Missing Flex target"),
        ):
            release_pipeline.package(self.root, self.plan)
        self.assertFalse((self.root / "output").exists())


if __name__ == "__main__":
    unittest.main()

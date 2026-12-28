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

"""Validate the repaired multi-Torch wheel, including the actual loaded A5 plugin."""

import base64
import csv
import hashlib
import io
import json
import os
import sys
import sysconfig
from email.parser import BytesParser
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from release_plan import FLEX, PLUGIN, SOCS, TORCH, check


def check_flex(wheel, names, python_version):
    seed = "mindiesd/_block_causal_seed/"
    check(seed + "variants.json" in names, "Missing prebuilt Flex index")
    records = json.loads(wheel.read(seed + "variants.json"))
    expected = [[python_version, *TORCH[v], "2.2.0"] for v in FLEX]
    check(sorted(r["selector"][:4] for r in records) == sorted(expected), "Wrong Flex matrix")
    for record in records:
        selector = record["selector"]
        key = hashlib.sha256(json.dumps(selector).encode()).hexdigest()[:24]
        check(len(selector) == 5 and record["id"] == key, "Bad Flex selector")
        check(set(record["dtypes"]) == {"torch.bfloat16", "torch.float16"}, "Bad Flex dtypes")
        check(seed + key + "/origin.json" in names, f"Missing Flex payload {key}")
    for variant in FLEX:
        prefix = f"mindiesd/plugin/{variant}/flash_attn/flash_attn_npu_4/"
        check(prefix + "__init__.py" in names, f"Missing Flex adapter {variant}")


def check_operators(wheel, names):
    ops = [p for p in names if p.startswith("mindiesd/ops/vendors/")]
    check(
        any(p.endswith(".so") and wheel.getinfo(p).file_size for p in ops),
        "No operator library",
    )
    kernel = "/op_impl/ai_core/tbe/kernel/"
    for soc in SOCS:
        check(
            any(f"{kernel}{soc}/" in p and p.endswith(".o") and wheel.getinfo(p).file_size for p in ops),
            f"Missing {soc} compiled kernels",
        )
        check(
            any(
                p.endswith(f"{kernel}config/{soc}/binary_info_config.json") and wheel.getinfo(p).file_size for p in ops
            ),
            f"Missing {soc} kernel config",
        )


def inspect_wheel(path, version, python_version, tag):
    check(path.name == f"mindiesd-{version}-{tag}.whl", "Expected repaired cp312 wheel")
    info = f"mindiesd-{version}.dist-info"
    with ZipFile(path) as wheel:
        members = [entry for entry in wheel.namelist() if not entry.endswith("/")]
        names = set(members)
        check(len(names) == len(members), "Duplicate wheel paths")
        check(
            all(
                not n.startswith("/") and ".." not in n.split("/") and ".libs/" not in n and "\\" not in n
                for n in names
            ),
            "Unsafe wheel path or unexpected vendored library",
        )
        check(
            [n for n in names if n.endswith(".dist-info/METADATA")] == [info + "/METADATA"],
            "Unexpected metadata path",
        )
        pkg = BytesParser().parsebytes(wheel.read(info + "/METADATA"))
        tags = BytesParser().parsebytes(wheel.read(info + "/WHEEL"))
        check(pkg["Name"] == "mindiesd" and pkg["Version"] == version, "Metadata mismatch")
        requirements = [Requirement(r) for r in pkg.get_all("Requires-Dist", [])]
        catlass = [r for r in requirements if canonicalize_name(r.name) == "ascend-catlass-dsl"]
        check(
            len(catlass) == 1 and catlass[0] == Requirement("ascend-catlass-dsl==2.2.0"),
            "Missing or incorrect CATLASS runtime dependency",
        )
        check(
            tags.get_all("Tag") == [tag] and tags["Root-Is-Purelib"] == "false",
            "Bad WHEEL tags",
        )
        plugins = {f"mindiesd/plugin/{v}/{PLUGIN}" for v in TORCH}
        check({p for p in names if p.endswith("/" + PLUGIN)} == plugins, "Unexpected plugin matrix")
        check(all(wheel.getinfo(p).file_size > 0 for p in plugins), "Empty plugin")
        check_operators(wheel, names)
        check_flex(wheel, names, python_version)
        record = info + "/RECORD"
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode("utf-8"))))
        check(len(rows) == len(names) and {r[0] for r in rows} == names, "RECORD mismatch")
        for filename, checksum, size in rows:
            if filename == record:
                check(not checksum and not size, "Invalid RECORD self-entry")
                continue
            data = wheel.read(filename)  # Also verifies ZIP CRC.
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            check(
                checksum == "sha256=" + encoded and size == str(len(data)),
                f"Bad RECORD: {filename}",
            )


def check_environment(variant, npu):
    import torch

    site = Path(sysconfig.get_path("purelib")).resolve()
    for package in ("torch", "torch_npu"):
        origin = Path(find_spec(package).origin).resolve()
        check(origin.parent.parent == site, f"{package} resolved to {origin}, expected installation under {site}")
    versions = [metadata.version("torch"), metadata.version("torch-npu")]
    check(versions == TORCH[variant] and torch.__version__ == versions[0], f"{variant}: {versions}")
    check(torch.compiled_with_cxx11_abi(), f"Unexpected C++ ABI for {variant}")
    if npu:
        import torch_npu

        check(
            torch.npu.is_available() and torch_npu.npu.get_soc_version() == 260,
            "Expected Ascend A5",
        )
        print("Device:", torch.npu.get_device_name(0))
    print("Validated versions:", variant, versions)


def verify_install(install, variant, version):
    sys.path.insert(0, str(install))
    # The wheel must set ASCEND_CUSTOM_OPP_PATH before the first NPU query initializes CANN.
    import mindiesd

    package = install / "mindiesd"
    check(Path(mindiesd.__file__).resolve().parent == package, "Imported a pre-existing installation")
    check(metadata.version("mindiesd") == version, "Wrong installed version")
    check_environment(variant, True)
    import torch

    loaded = {Path(p).resolve() for p in torch.ops.loaded_libraries if Path(p).name == PLUGIN}
    check(loaded == {package / "plugin" / variant / PLUGIN}, f"Unexpected loaded plugin: {loaded}")
    for dtype in (torch.bfloat16, torch.float16):
        a = torch.full((1, 256, 3072), 11, dtype=dtype, device="npu")
        b = torch.full_like(a, 2)
        c = torch.full((1, 1, 3072), 3, dtype=dtype, device="npu")
        out = torch.ops.mindiesd.mul_add(a, b, c)
        expected = a.cpu().float() + b.cpu().float() * c.cpu().float()
        torch.testing.assert_close(out.cpu().float(), expected, atol=0, rtol=0)
        torch.npu.synchronize()
        print(f"{variant}: mul_add {dtype} exact")


def library_paths():
    libraries = [Path(find_spec(p).origin).parent / "lib" for p in ("torch", "torch_npu")]
    libraries.append(Path(sysconfig.get_config_var("LIBDIR")))
    check(all(p.is_dir() for p in libraries), f"Missing runtime library directory: {libraries}")
    return os.pathsep.join(map(str, libraries))


if __name__ == "__main__":
    if sys.argv[1] == "library-paths":
        print(library_paths())
    elif sys.argv[1] == "environment":
        check_environment(sys.argv[2], sys.argv[3] == "a5")
    elif sys.argv[1] == "installed":
        verify_install(Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4])
    else:
        raise SystemExit("Expected library-paths, environment or installed")

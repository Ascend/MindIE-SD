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

"""Archive the current run's A5-verified ARM and x86 wheels in the OBS canary directory."""

import json
import os
import re
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from release_plan import ARCHES, FLEX, RUN_FIELDS, TORCH, check, check_plan, digest, identity, save, verify_wheel_files

BUCKET = "mindie"
ENDPOINT = "https://obs.cn-north-4.myhuaweicloud.com"
PREFIX = "artifact/gitcode/MindIE-SD/release-ci/canary"
RETENTION_DAYS = 90


def verified_bundle(root, run, arch):
    check(root.is_dir() and not root.is_symlink(), "Missing or unsafe verified directory")
    # Keep the manifest byte-identical across retries on different runners.
    files = sorted(root.iterdir())
    check(all(p.is_file() and not p.is_symlink() for p in files), "Unsafe verified file")
    plan = json.loads((root / "build-manifest.json").read_text(encoding="utf-8"))
    report = json.loads((root / "test-report.json").read_text(encoding="utf-8"))
    check_plan(plan, run, arch)
    for key in (*RUN_FIELDS, "source_sha", "sha256", "version", "tag"):
        check(report.get(key) == plan[key], f"Test report mismatch: {key}")
    check(
        report["device"] == "A5" and report["mul_add_dtypes"] == ["float16", "bfloat16"],
        "Missing A5 precision tests",
    )
    check(report["passed"] == list(TORCH) and report["spans_passed"] == FLEX, "Incomplete A5 coverage")
    wheel = verify_wheel_files(root, plan)
    check(len(files) == 4, "Unexpected verified files")
    hashes = {f"{arch}/{p.name}": plan["sha256"] if p == wheel else digest(p) for p in files}
    return plan, hashes


def verified_release(root, run):
    check(root.is_dir() and not root.is_symlink(), "Missing or unsafe release directory")
    builds, hashes = {}, {}
    for arch in ARCHES:
        plan, bundle = verified_bundle(root / arch, run, arch)
        builds[arch] = plan
        hashes.update(bundle)
    release = dict(run, builds=builds)
    for field in ("version", "source_sha", "image"):
        values = {plan[field] for plan in builds.values()}
        check(len(values) == 1, f"Builds disagree on {field}")
        release[field] = values.pop()
    return release, hashes


def remote_matches(client, key, expected, expiries):
    with TemporaryDirectory() as tmp:
        copy = Path(tmp) / "readback"
        result = client.getObject(BUCKET, key, downloadPath=str(copy))
        if result.status == 404 and result.errorCode == "NoSuchKey":
            return False
        check(result.status == 200, f"OBS GET {key} failed: HTTP {result.status}")
        check(digest(copy) == expected, f"OBS readback mismatch: {key}")
        expiry = getattr(getattr(result, "body", None), "expiration", None)
        if expiry:
            match = re.search(r'expiry-date="([^"]+)"', expiry)
            check(match, f"Invalid OBS expiration: {key}")
            deadline = parsedate_to_datetime(match[1])
            check(deadline > datetime.now(timezone.utc), f"Expired OBS object: {key}")
            expiries.append(deadline)
        else:
            print(f"Expiration unverified for {key}: OBS did not report a date")
        return True


def put_verified(client, key, path, expected, expiries):
    from obs import PutObjectHeader

    result = client.putFile(
        BUCKET,
        key,
        str(path),
        headers=PutObjectHeader(expires=RETENTION_DAYS),
        extensionHeaders={"x-obs-forbid-overwrite": "true"},
    )
    # A concurrent writer may win the conditional PUT. Its bytes must still match.
    check(200 <= result.status < 300 or result.status == 409, f"OBS PUT {key} failed: HTTP {result.status}")
    check(remote_matches(client, key, expected, expiries), f"Missing OBS object after PUT: {key}")


def upload_bundle(root, run, client):
    plan, hashes = verified_release(root, run)
    check(plan["image"] == os.environ["RELEASE_IMAGE"], "Workflow and build images differ")
    prefix = f"{PREFIX}/{plan['version']}/{plan['run_id']}"
    with TemporaryDirectory() as tmp:
        marker = Path(tmp) / "release-manifest.json"
        save(marker, dict(plan, obs_prefix=prefix, files=hashes))
        hashes[marker.name] = digest(marker)

        # Check every existing key before writing. Publish the manifest last.
        expiries = []
        missing = [
            name for name, sha in hashes.items() if not remote_matches(client, f"{prefix}/{name}", sha, expiries)
        ]
        check(not missing or marker.name in missing, "Incomplete OBS archive with a release manifest")
        for name in missing:
            path = marker if name == marker.name else root / name
            if path == marker and expiries:
                check(min(expiries) > datetime.now(timezone.utc), "OBS object expired during upload")
            put_verified(client, f"{prefix}/{name}", path, hashes[name], expiries)
        if expiries:
            print(f"Earliest reported OBS expiration: {min(expiries).isoformat()} ({len(expiries)}/{len(hashes)})")
    return f"obs://{BUCKET}/{prefix}/"


def obs_client():
    from certifi import where
    from obs import ObsClient

    ak = os.getenv("MINDIE_OBS_AK", "").strip()
    sk = os.getenv("MINDIE_OBS_SK", "").strip()
    check(ak, "Missing MINDIE_OBS_AK")
    check(sk, "Missing MINDIE_OBS_SK")
    client = ObsClient(access_key_id=ak, secret_access_key=sk, server=ENDPOINT, ssl_verify=where())
    client.context.check_hostname = True
    return client


if __name__ == "__main__":
    with closing(obs_client()) as obs:
        location = upload_bundle(Path("verified"), identity(), obs)
        print(f"Verified OBS archive: {location}")

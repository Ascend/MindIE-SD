# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build the bilingual documentation locally or in the Read the Docs layout."""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from check_site import LANGUAGES, SiteError, check_site  # pylint: disable=no-name-in-module

DOCS_DIR = Path(__file__).resolve().parent
REPOSITORY = DOCS_DIR.parent
LOGGER = logging.getLogger(__name__)


def build_lang(language, output, warning_file=None):
    env = {**os.environ, "SPHINX_LANGUAGE": language}
    command = [sys.executable, "-m", "sphinx", "-b", "html", "-c", str(DOCS_DIR)]
    if warning_file is not None:
        env["READTHEDOCS"] = "True"
        command.extend(
            [
                "-E",
                "-a",
                "-d",
                str(warning_file.with_suffix(".doctrees")),
                "-w",
                str(warning_file),
            ]
        )
    command.extend([str(DOCS_DIR / language), str(output)])
    LOGGER.info("Building %s documentation in %s", language, output)
    subprocess.run(command, env=env, check=True)


def create_default_index(output, subdir):
    (output / "index.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="0; url=zh/{subdir}index.html">
  <title>MindIE SD Documentation</title>
</head>
<body>
  <p>Redirecting to <a href="zh/{subdir}index.html">Chinese documentation</a>...</p>
  <p>English version: <a href="en/{subdir}index.html">English documentation</a></p>
</body>
</html>
""",
        encoding="utf-8",
    )


def source_state():
    # Read the Docs supplies the revision of its managed checkout.
    if os.environ.get("READTHEDOCS") == "True" and (commit := os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")):
        return commit, False

    try:
        git_options = {"cwd": REPOSITORY, "text": True, "stderr": subprocess.DEVNULL}
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], **git_options).strip()
        changed = subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "docs/",
                ".readthedocs.yaml",
                "examples/cache/cache.py",
                "mindiesd/compilation/mindie_sd_backend.py",
            ],
            **git_options,
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(changed)


def build_site(output):
    """Build in a fresh directory using the production URL layout."""
    source = source_state()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SiteError(f"{output}: expected an empty site output directory")

    with TemporaryDirectory(prefix="mindie-sphinx-") as scratch:
        unreadable = []
        for language in LANGUAGES:
            warnings = Path(scratch) / f"{language}.log"
            build_lang(language, output / language, warnings)
            # Both languages have a clean baseline for this diagnostic.
            unreadable.extend(
                line
                for line in warnings.read_text(encoding="utf-8").splitlines()
                if line.rstrip().endswith("[toc.not_readable]")
            )
        if unreadable:
            raise SiteError("Unreadable toctree entries:\n" + "\n".join(unreadable))

    create_default_index(output, "")
    check_site(output)
    if source_state() != source:
        raise SiteError("The documentation source commit changed during the build")
    if source[0] is None:
        LOGGER.warning("No source revision available. Built and verified the site without build-info.json.")
        return
    (output / "build-info.json").write_text(
        json.dumps({"commit": source[0], "dirty": source[1]}) + "\n", encoding="utf-8"
    )
    LOGGER.info("Verified bilingual site at %s (commit %s, dirty=%s)", output, *source)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-output", type=Path, help="build and verify release-layout HTML")
    args = parser.parse_args()
    try:
        if args.site_output is not None:
            build_site(args.site_output)
        else:
            output = DOCS_DIR / "_build"
            for language in LANGUAGES:
                build_lang(language, output / language / "html")
            create_default_index(output, "html/")
            LOGGER.info("Preview with python -m http.server 8080 --directory docs/_build")
    except (OSError, SiteError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Documentation build failed: {error}\n")


if __name__ == "__main__":
    main()

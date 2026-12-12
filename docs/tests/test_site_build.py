# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# SPDX-License-Identifier: MulanPSL-2.0

"""Regression tests for release HTML validation."""

import unittest
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp

from docs.check_site import SiteError, check_site


class TestSite(unittest.TestCase):
    def setUp(self):
        self.site = Path(mkdtemp())
        self.addCleanup(rmtree, self.site)
        self.setup_page = "developer_guide/dev_setup.html"
        self.write("index.html", '<meta http-equiv="refresh" content="0; url=zh/index.html">')
        for locale, other, lang in (("zh", "en", "zh-CN"), ("en", "zh", "en")):
            self.write(f"{locale}/index.html", f'<html lang="{lang}"><title>MindIE SD</title>')
            self.write(f"{locale}/_static/site.css", "body { color: black; }")
            self.write(f"{locale}/_static/site.js", "console.log('docs');")
            self.write(
                f"{locale}/{self.setup_page}",
                f'<html lang="{lang}"><title>MindIE SD</title>'
                '<link rel="stylesheet" href="../_static/site.css">'
                '<script src="../_static/site.js"></script>'
                f'<a class="language-switch-link" data-lang-path="{other}"'
                f' href="../../{other}/{self.setup_page}">Switch</a>',
            )

    def write(self, relative_path, content):
        page = self.site / relative_path
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(content, encoding="utf-8")

    def test_accepts_a_release_site(self):
        check_site(self.site)

    def test_rejects_a_missing_homepage(self):
        (self.site / "en/index.html").unlink()
        with self.assertRaisesRegex(SiteError, "en/index.html"):
            check_site(self.site)

    def test_rejects_an_incorrect_root_redirect(self):
        self.write("index.html", '<meta http-equiv="refresh" content="0; url=en/index.html">')
        with self.assertRaisesRegex(SiteError, "index.html.*redirect"):
            check_site(self.site)

    def test_rejects_the_wrong_language_switch_target(self):
        page = self.site / "en" / self.setup_page
        page.write_text(page.read_text(encoding="utf-8").replace("../../zh/", "../../en/"), encoding="utf-8")
        with self.assertRaisesRegex(SiteError, "en/developer_guide/dev_setup.html.*switch"):
            check_site(self.site)

    def test_rejects_a_script_that_rewrites_language_switch_links(self):
        page = self.site / "en" / self.setup_page
        page.write_text(
            page.read_text(encoding="utf-8") + "<script>querySelectorAll('language-switch-link')</script>",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SiteError, "inline scripts.*rewrite"):
            check_site(self.site)

    def test_rejects_a_missing_stylesheet(self):
        (self.site / "en/_static/site.css").unlink()
        with self.assertRaisesRegex(SiteError, "en/_static/site.css"):
            check_site(self.site)

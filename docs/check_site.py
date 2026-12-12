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

"""Validate the generated bilingual site before publishing it."""

import re
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

SITE_PREFIX = "/en/latest/"
LANGUAGES = ("zh", "en")
GUIDE = "developer_guide/dev_setup.html"
ROOT_REDIRECT = re.compile(r"\s*0\s*;\s*(?i:url)\s*=\s*zh/index\.html\s*")


class SiteError(RuntimeError):
    """The build did not produce a usable documentation site."""


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.language = ""
        self.redirects = []
        self.switch_links = []
        self.assets = {"stylesheet": [], "script": []}
        self.inline_scripts = []
        self.in_inline_script = False

    def handle_starttag(self, tag, attrs):
        attributes = {key: value or "" for key, value in attrs}
        if tag == "html":
            self.language = attributes.get("lang", "")
        elif tag == "meta" and attributes.get("http-equiv", "").lower() == "refresh":
            self.redirects.append(attributes.get("content", ""))
        elif tag == "a" and "language-switch-link" in attributes.get("class", "").split():
            self.switch_links.append((attributes.get("data-lang-path"), attributes.get("href", "")))
        elif tag == "link" and "stylesheet" in attributes.get("rel", "").lower().split():
            self.assets["stylesheet"].append(attributes.get("href", ""))
        elif tag == "script" and "src" in attributes:
            self.assets["script"].append(attributes["src"])
        elif tag == "script":
            self.inline_scripts.append("")
            self.in_inline_script = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_inline_script = False

    def handle_data(self, data):
        if self.in_inline_script:
            self.inline_scripts[-1] += data


def read_page(site, name):
    path = site / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SiteError(f"{name}: missing or empty generated HTML")
    page = Page()
    page.feed(path.read_text(encoding="utf-8"))
    return page


def local_target(page, url):
    target = urlsplit(urljoin(SITE_PREFIX + page, url))
    if target.scheme or target.netloc:
        return None
    if not url or url.startswith("//"):
        return None
    path = unquote(target.path)
    if not path.startswith(SITE_PREFIX):
        raise SiteError(f"{page}: invalid site-relative target {url!r}")
    return path[len(SITE_PREFIX) :]


def check_site(site):
    """Verify public entry pages, bilingual navigation and representative assets."""
    index = read_page(site, "index.html")
    if len(index.redirects) != 1 or not ROOT_REDIRECT.fullmatch(index.redirects[0]):
        raise SiteError("index.html: expected a redirect to zh/index.html")

    for language, other in (("zh", "en"), ("en", "zh")):
        name = f"{language}/{GUIDE}"
        page = read_page(site, name)
        for path in (f"{language}/index.html", name):
            language_page = read_page(site, path)
            if language_page.language.lower().replace("_", "-").split("-")[0] != language:
                raise SiteError(f"{path}: expected HTML language {language!r}")
        if any("language-switch-link" in script for script in page.inline_scripts):
            raise SiteError(f"{name}: inline scripts must not rewrite language-switch links")

        hrefs = [href for locale, href in page.switch_links if locale == other]
        if len(hrefs) != 1 or local_target(name, hrefs[0]) != f"{other}/{GUIDE}":
            raise SiteError(f"{name}: language switch must lead to {other}/{GUIDE}")

        for kind, urls in page.assets.items():
            targets = [target for url in urls if (target := local_target(name, url)) is not None]
            if not targets:
                raise SiteError(f"{name}: missing local {kind} reference")
            for target in targets:
                resource = site / target
                if (
                    not resource.resolve().is_relative_to(site.resolve())
                    or not resource.is_file()
                    or resource.stat().st_size == 0
                ):
                    raise SiteError(f"{name}: missing local {kind} {target}")

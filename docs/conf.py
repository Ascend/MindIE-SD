# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sphinx configuration for MindIE SD documentation."""

import os
import shutil
from pathlib import Path
from posixpath import dirname, relpath

PROJECT = "MindIE SD"
COPYRIGHT_TEXT = "2024-2026, Huawei Technologies Co., Ltd."
AUTHOR = "Huawei Technologies Co., Ltd."
EXTENSIONS = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]

SOURCE_SUFFIX = {
    ".md": "markdown",
}

EXCLUDE_PATTERNS = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

TEMPLATES_PATH = ["_templates"]
HTML_STATIC_PATH = ["_static"]

MYST_ENABLE_EXTENSIONS = [
    "colon_fence",
    "deflist",
]
MYST_HEADING_ANCHORS = 3
SUPPRESS_WARNINGS = [
    "image.not_readable",
    "myst.header",
    "myst.xref_missing",
    "toc.not_included",
]

HTML_THEME = "sphinx_book_theme"
HTML_TITLE = "MindIE SD Documentation"
HTML_THEME_OPTIONS = {
    "repository_url": "https://gitcode.com/Ascend/MindIE-SD",
    "repository_provider": "gitlab",
    "use_repository_button": True,
    "path_to_docs": "docs",
    "article_header_end": ["language-switcher.html", "article-header-buttons.html"],
}

_current_lang = "zh" if os.environ.get("SPHINX_LANGUAGE") == "zh" else "en"

if _current_lang == "zh":
    language = "zh_CN"
    HTML_TITLE = "MindIE SD \u6587\u6863"
else:
    language = "en"

# Read the Docs publishes <lang>/index.html. Local builds include /html/.
_on_rtd = os.environ.get("READTHEDOCS") == "True"
_html_dir = "" if _on_rtd else "html/"
_language_names = {"en": "English", "zh": "\u4e2d\u6587"}

if not _on_rtd:
    SUPPRESS_WARNINGS.append("toc.not_readable")


def _inject_language_switcher(app, pagename, templatename, context, doctree):
    docs_dir = Path(app.srcdir).parent
    current_dir = dirname(f"{_current_lang}/{_html_dir}{pagename}.html")
    items = []
    for locale, name in _language_names.items():
        target_page = pagename
        if locale != _current_lang and not (docs_dir / locale / f"{pagename}.md").is_file():
            target_page = "index"
        target = f"{locale}/{_html_dir}{target_page}.html"
        items.append({"name": name, "url": relpath(target, current_dir), "lang_path": locale})
    context["current_language_name"] = _language_names[_current_lang]
    context["language_switcher_items"] = items


def _copy_shared_assets(app, exc):
    srcdir = app.srcdir
    if os.path.basename(srcdir) in ("zh", "en"):
        docs_dir = os.path.dirname(srcdir)
    else:
        docs_dir = srcdir
    outdir = app.outdir
    asset_destinations = {
        "figures": outdir,
        "tech_report": os.path.dirname(outdir),
    }
    for asset, destination in asset_destinations.items():
        src = os.path.join(docs_dir, asset)
        dst = os.path.join(destination, asset)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)


def setup(app):
    app.connect("html-page-context", _inject_language_switcher)
    app.connect("build-finished", _copy_shared_assets)


globals().update(
    {
        "project": PROJECT,
        "copyright": COPYRIGHT_TEXT,
        "author": AUTHOR,
        "language": language,
        "extensions": EXTENSIONS,
        "source_suffix": SOURCE_SUFFIX,
        "exclude_patterns": EXCLUDE_PATTERNS,
        "templates_path": TEMPLATES_PATH,
        "html_static_path": HTML_STATIC_PATH,
        "myst_enable_extensions": MYST_ENABLE_EXTENSIONS,
        "myst_heading_anchors": MYST_HEADING_ANCHORS,
        "suppress_warnings": SUPPRESS_WARNINGS,
        "html_theme": HTML_THEME,
        "html_title": HTML_TITLE,
        "html_theme_options": HTML_THEME_OPTIONS,
    }
)

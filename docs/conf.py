"""Sphinx configuration for wager documentation (mirrors Impulso & GPJax)."""

from __future__ import annotations

import os

project = "wager"
author = "Thomas Pinder"
copyright = "2026, Thomas Pinder"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

source_suffix = {
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
    ".py": "myst-nb",
    ".rst": "restructuredtext",
}
nb_custom_formats = {".py": ["jupytext.reads", {"fmt": "py:percent"}]}

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "conf.py",
    "**.ipynb_checkpoints",
    "agents/**",
    "adr/**",
    "tutorials/_*.py",
]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3

nb_execution_mode = "cache"
nb_execution_cache_path = os.path.join(
    os.path.dirname(__file__), "_build", ".jupyter_cache"
)
nb_execution_timeout = 300
nb_execution_raise_on_error = os.environ.get("WAGER_DOCS_RESILIENT") != "1"
nb_merge_streams = True

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"

html_theme = "shibuya"
html_title = "wager"
html_baseurl = "https://wager.quantclimate.com/"
html_static_path = ["stylesheets"]
html_css_files = ["extra.css"]
html_extra_path = ["_redirects"]

html_theme_options = {
    "accent_color": "crimson",
    "github_url": "https://github.com/QuantClimate/wager",
    "globaltoc_expand_depth": 1,
}

"""Sphinx configuration for wager documentation (mirrors Impulso & GPJax)."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

import pybtex.plugin
import sphinxcontrib.bibtex.plugin
from pybtex.style.formatting.alpha import Style as AlphaStyle
from pybtex.style.labels import BaseLabelStyle
from sphinxcontrib.bibtex.style.names.last import LastNameStyle
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import AuthorYearReferenceStyle

# -- Project information -----------------------------------------------------
project = "wager"
author = "Thomas Pinder"
copyright = "2026, Thomas Pinder"

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_nb",  # MyST markdown + executable notebooks (enables myst_parser)
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # Google-style docstrings
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_codeautolink",  # link API names in example code to the reference
    "sphinx_sitemap",  # emit sitemap.xml
    "sphinxcontrib.bibtex",  # BibTeX citations via {cite:t} and refs.bib
    "sphinxext.opengraph",  # og: link-preview metadata
]

templates_path = ["_templates"]

# Tutorials are jupytext py:percent notebooks; MyST-NB reads them via jupytext.
source_suffix = {
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
    ".py": "myst-nb",
    ".rst": "restructuredtext",
}
nb_custom_formats = {".py": ["jupytext.reads", {"fmt": "py:percent"}]}

default_role = "literal"

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "conf.py",
    "**.ipynb_checkpoints",
    "agents/**",
    "adr/**",
    "standards/**",
    "tutorials/_*.py",
]

# -- MyST / MyST-NB ----------------------------------------------------------
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "tasklist",
    "html_image",
    "attrs_inline",
]
myst_dmath_double_inline = True
myst_heading_anchors = 3

nb_execution_mode = "cache"
nb_execution_cache_path = os.path.join(
    os.path.dirname(__file__), "_build", ".jupyter_cache"
)
nb_execution_timeout = 300
nb_execution_raise_on_error = os.environ.get("WAGER_DOCS_RESILIENT") != "1"
nb_execution_show_tb = True
nb_merge_streams = True

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# -- Numbered figures, tables and equations ----------------------------------
numfig = True
math_eqref_format = "Eq. {number}"
math_numfig = False


# -- Citations (sphinxcontrib-bibtex) ----------------------------------------
def _round_brackets() -> BracketStyle:
    return BracketStyle(left="(", right=")")


@dataclass
class _RoundAuthorYearReferenceStyle(AuthorYearReferenceStyle):
    """Author-year citations with round parentheses instead of square brackets."""

    bracket_parenthetical: BracketStyle = field(default_factory=_round_brackets)
    bracket_textual: BracketStyle = field(default_factory=_round_brackets)
    bracket_author: BracketStyle = field(default_factory=_round_brackets)
    bracket_label: BracketStyle = field(default_factory=_round_brackets)
    bracket_year: BracketStyle = field(default_factory=_round_brackets)


class _AuthorYearLabelStyle(BaseLabelStyle):
    """Bibliography labels formatted as 'Author, Year' (with 'et al.' for 3+)."""

    _name_style = LastNameStyle()

    def _surname(self, person) -> str:
        return self._name_style.format(person).format().render_as("text")

    def _format_label(self, entry) -> str:
        persons = entry.persons.get("author") or entry.persons.get("editor")
        if persons:
            if len(persons) == 1:
                who = self._surname(persons[0])
            elif len(persons) == 2 and str(persons[1]) != "others":
                who = f"{self._surname(persons[0])} and {self._surname(persons[1])}"
            else:
                who = f"{self._surname(persons[0])} et al."
        else:
            who = entry.fields.get("key") or entry.key
        year = entry.fields.get("year", "n.d.")
        return f"{who}, {year}"

    def format_labels(self, sorted_entries):
        labels = [self._format_label(entry) for entry in sorted_entries]
        counts = Counter(labels)
        seen: Counter[str] = Counter()
        for label in labels:
            if counts[label] == 1:
                yield label
            else:
                yield f"{label}{chr(ord('a') + seen[label])}"
                seen[label] += 1


class _AuthorYearBibStyle(AlphaStyle):
    """Alphabetical bibliography style with author-year entry labels."""

    default_label_style = "author_year"


pybtex.plugin.register_plugin(
    "pybtex.style.labels",
    "author_year",
    _AuthorYearLabelStyle,
    force=True,
)
pybtex.plugin.register_plugin(
    "pybtex.style.formatting",
    "author_year",
    _AuthorYearBibStyle,
    force=True,
)
sphinxcontrib.bibtex.plugin.register_plugin(
    "sphinxcontrib.bibtex.style.referencing",
    "author_year_round",
    _RoundAuthorYearReferenceStyle,
    force=True,
)

bibtex_bibfiles = ["refs.bib"]
bibtex_default_style = "author_year"
bibtex_reference_style = "author_year_round"

# -- sphinx-codeautolink -----------------------------------------------------
codeautolink_autodoc_inject = True

# -- HTML output -------------------------------------------------------------
html_theme = "shibuya"
html_title = "wager"
html_baseurl = "https://wager.quantclimate.com/"
sitemap_url_scheme = "{link}"

# -- Open Graph link previews (sphinxext-opengraph) --------------------------
ogp_site_url = html_baseurl
ogp_enable_meta_description = True
ogp_social_cards = {"enable": False}

html_static_path = ["stylesheets"]
html_css_files = ["extra.css"]
html_extra_path = ["_redirects", "_headers"]

html_theme_options = {
    # `accent_color` names the Radix token family; stylesheets/extra.css
    # re-tones the crimson scale to the QuantClimate ledger oxblood.
    "accent_color": "crimson",
    "color_mode": "auto",  # follow the reader's light/dark preference
    "github_url": "https://github.com/QuantClimate/wager",
    "nav_links": [
        {"title": "PyPI", "url": "https://pypi.org/project/wager"},
    ],
    # shibuya renders the sidebar with `toctree(maxdepth=theme_toctree_maxdepth)`,
    # and any non-zero value overrides `:maxdepth:` on each toctree in index.md
    # (so autosummary stubs under the API page would leak into the sidebar).
    # 0 hands depth control back to each toctree's `:maxdepth:`.
    "toctree_maxdepth": 0,
    # Open every level-1 entry so each caption group lists its pages flat
    # instead of hiding them behind a chevron.
    "globaltoc_expand_depth": 1,
}

html_context = {
    "github_user": "QuantClimate",
    "github_repo": "wager",
    "github_version": "main",
    "doc_path": "docs",
}

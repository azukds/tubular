"""Configuration file for the Sphinx documentation builder."""
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import re
import sys

sys.path.insert(0, os.path.abspath("../../"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "tubular"
project_copyright = "2025, Allianz UK Data Science Team"
author = "Allianz UK Data Science Team"
release = "tubular.__version__"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_rtd_theme",
]


intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "narwhals": ("https://narwhals-dev.github.io/narwhals", None),
}

templates_path = ["_templates"]
exclude_patterns = []

# docstrings are written with markdown style ```pycon fences (which are also run
# as doctests), so these are converted to rst code blocks when building docs
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True

_FENCE_OPEN = "```pycon"
_FENCE_CLOSE = "```"


def _convert_fences(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    app: object,  # ruff: ignore[unused-function-parameter]
    what: str,  # ruff: ignore[unused-function-parameter]
    name: str,  # ruff: ignore[unused-function-parameter]
    obj: object,  # ruff: ignore[unused-function-parameter]
    options: object,  # ruff: ignore[unused-function-parameter]
    lines: list[str],
) -> None:
    """Convert markdown ```pycon fences in docstrings to rst code blocks.

    Also drops the colon from google-like "Returns:" headers sitting above
    numpy-style underlines (the repo style), so napoleon recognises them.
    """
    source = list(lines)
    out = []
    in_block = False
    for i, line in enumerate(source):
        stripped = line.strip()
        if (
            re.fullmatch(r"\s*(Attributes|Example|Examples|Returns|Raises):\s*", line)
            and i + 1 < len(source)
            and re.fullmatch(r"\s*-+\s*", source[i + 1])
        ):
            header = line.rstrip()[:-1]
            out.extend(
                [
                    header,
                    header[: len(header) - len(header.lstrip())]
                    + "-" * len(header.strip()),
                ]
            )
        elif (
            i > 0
            and re.fullmatch(r"\s*-+\s*", line)
            and re.fullmatch(
                r"\s*(Attributes|Example|Examples|Returns|Raises):\s*", source[i - 1]
            )
        ):
            continue
        elif not in_block and stripped == _FENCE_OPEN:
            in_block = True
            out.extend(["", ".. code-block:: pycon", ""])
        elif in_block and stripped == _FENCE_CLOSE:
            in_block = False
            out.append("")
        elif in_block:
            out.append("   " + line if stripped else "")
        else:
            out.append(line)
    lines[:] = out


def _skip_sklearn_request_methods(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    app: object,  # ruff: ignore[unused-function-parameter]
    what: str,  # ruff: ignore[unused-function-parameter]
    name: str,
    obj: object,  # ruff: ignore[unused-function-parameter]
    skip: bool,
    options: object,  # ruff: ignore[unused-function-parameter]
) -> bool:
    """Skip sklearn generated set_*_request methods, which use sklearn-only refs.

    Returns
    -------
    bool
        whether to skip the member

    """
    return skip or (name.startswith("set_") and name.endswith("_request"))


def setup(app) -> None:  # ruff: ignore[unannotated-parameter]
    """Register sphinx hooks."""
    app.connect("autodoc-skip-member", _skip_sklearn_request_methods)
    app.connect("autodoc-process-docstring", _convert_fences)


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".

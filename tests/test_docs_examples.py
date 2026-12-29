"""Run the python code examples in the README and docs pages.

Examples in prose docs are not covered by the doctests on the package, so they
can go stale. Every ```python block in the README and every
``.. code-block:: python`` in docs/source is executed here, each in a fresh
namespace so that examples have to be self-contained (as a reader would copy them).
Only that the code runs is checked, not the printed output.
"""

import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

MARKDOWN_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
RST_BLOCK = re.compile(
    r"^\.\. code-block:: python\n\n((?:[ ]+.*\n|\n)+)",
    re.MULTILINE,
)


def _collect_examples() -> list:
    examples = []

    readme = ROOT / "README.md"
    for i, code in enumerate(MARKDOWN_BLOCK.findall(readme.read_text())):
        examples.append(pytest.param(code, id=f"README.md[{i}]"))

    for path in sorted((ROOT / "docs" / "source").glob("*.rst")):
        for i, code in enumerate(RST_BLOCK.findall(path.read_text())):
            examples.append(
                pytest.param(textwrap.dedent(code), id=f"{path.name}[{i}]"),
            )

    return examples


EXAMPLES = _collect_examples()


def test_examples_found():
    """Guard against the regexes silently matching nothing."""
    ids = {param.id for param in EXAMPLES}

    assert any(i.startswith("README.md") for i in ids)
    assert any(i.startswith("getting_started.rst") for i in ids)


@pytest.mark.parametrize("code", EXAMPLES)
def test_example_runs(code):
    """Each documented example should run without error."""
    exec(code, {"__name__": "__docs_example__"})  # ruff: ignore[exec]

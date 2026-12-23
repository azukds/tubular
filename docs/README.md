# Building the docs

The docs are built with Sphinx from `docs/source`, and published on Read the Docs.

To build locally from the repo root:

```bash
pip install .
pip install --group docs   # or: uv sync --group docs
sphinx-build -b html docs/source docs/build/html
```

Docs dependencies live in the `docs` dependency group in `pyproject.toml`.
Docs builds run in CI with warnings treated as errors, so build locally with
`-W --keep-going` to check before pushing.

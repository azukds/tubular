import pytest

import tubular  # ruff: ignore[unused-import]  (imports all transformers, populating the registry)
from tubular.base import FEATURE_REGISTRY

FEATURES = [
    "polars_compatible",
    "pandas_compatible",
    "jsonable",
    "lazyframe_compatible",
]


def test_registry_is_populated():
    """Guard against the check below passing vacuously."""
    assert len(FEATURE_REGISTRY) > 0


@pytest.mark.parametrize("transformer_name", sorted(FEATURE_REGISTRY))
def test_all_transformers_support_all_features(transformer_name):
    """Every non-deprecated public transformer should support every feature."""
    unsupported = [
        feature
        for feature in FEATURES
        if not FEATURE_REGISTRY[transformer_name][feature]
    ]

    assert not unsupported, (
        f"{transformer_name} does not support: {unsupported}. "
        "Either add support, or mark the transformer as deprecated."
    )

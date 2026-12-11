"""Speed benchmarks for GroupRareCategoricalLevelsTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.nominal import GroupRareCategoricalLevelsTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_nominal_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # one level that was kept as non rare in fit, and one that was grouped
    nominal_dict = {"a": ["x"], "b": ["z"]}

    df = dataframe_init_dispatch(nominal_dict, library=library)

    return nw.from_native(df).with_columns(nw.col("a", "b").cast(nw.Categorical))


def _fitted_transformer() -> GroupRareCategoricalLevelsTransformer:
    """Set up transformer instance ready to transform.

    Fit attributes are set directly, instead of fitting on dummy data.
    """
    transformer = GroupRareCategoricalLevelsTransformer(
        columns=["a", "b"],
        cut_off_percent=0.2,
        rare_level_name="rare",
    )
    transformer.non_rare_levels = {"a": ["x", "y"], "b": ["w"]}
    transformer.training_data_levels = None
    return transformer


def test_transform_single_row(benchmark, get_single_row_nominal_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_nominal_df)

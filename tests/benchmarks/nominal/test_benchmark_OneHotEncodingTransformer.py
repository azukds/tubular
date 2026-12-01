"""Speed benchmarks for OneHotEncodingTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.nominal import OneHotEncodingTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_nominal_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # numeric columns whose values will be overwritten with a fixed value
    nominal_dict = {"a": ["x"], "b": ["w"]}

    df = dataframe_init_dispatch(nominal_dict, library=library)

    return nw.from_native(df)


def _fitted_transformer(df: nw.DataFrame) -> OneHotEncodingTransformer:
    """Set up transformer instance ready to transform.

    This transformer learns the column levels in fit, so fit it on the
    single row dataframe first.
    """
    transformer = OneHotEncodingTransformer(columns=["a", "b"])
    transformer.fit(df)
    return transformer


def test_transform_single_row(benchmark, get_single_row_nominal_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer(get_single_row_nominal_df)
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_nominal_df)

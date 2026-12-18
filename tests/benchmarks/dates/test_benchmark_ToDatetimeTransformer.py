"""Speed benchmarks for ToDatetimeTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.dates import ToDatetimeTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_dates_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # string date which will be parsed to a datetime
    dates_dict = {"a": ["27/09/1993 14:30:00"]}

    df = dataframe_init_dispatch(dates_dict, library=library)

    df = nw.from_native(df)

    return df.with_columns(nw.col("a").cast(nw.String))


def _fitted_transformer() -> ToDatetimeTransformer:
    """Set up transformer instance ready to transform.

    This transformer does not fit, so it is ready after init.
    """
    return ToDatetimeTransformer(columns=["a"], time_format="%d/%m/%Y %H:%M:%S")


def test_transform_single_row(benchmark, get_single_row_dates_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_dates_df)

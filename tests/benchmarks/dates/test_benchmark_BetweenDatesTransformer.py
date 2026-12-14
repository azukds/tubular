"""Speed benchmarks for BetweenDatesTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import datetime

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.dates import BetweenDatesTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_dates_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # middle date is between the bounds
    dates_dict = {
        "a": [datetime.datetime(1990, 9, 27, tzinfo=datetime.timezone.utc)],
        "b": [datetime.datetime(1991, 5, 22, tzinfo=datetime.timezone.utc)],
        "c": [datetime.datetime(1993, 4, 20, tzinfo=datetime.timezone.utc)],
    }

    df = dataframe_init_dispatch(dates_dict, library=library)

    df = nw.from_native(df)

    return df.with_columns(
        nw.col("a").cast(nw.Datetime(time_unit="us", time_zone="UTC")),
        nw.col("b").cast(nw.Datetime(time_unit="us", time_zone="UTC")),
        nw.col("c").cast(nw.Datetime(time_unit="us", time_zone="UTC")),
    )


def _fitted_transformer() -> BetweenDatesTransformer:
    """Set up transformer instance ready to transform.

    This transformer does not fit, so it is ready after init.
    """
    return BetweenDatesTransformer(
        columns=["a", "b", "c"], new_column_name="b_between_a_c"
    )


def test_transform_single_row(benchmark, get_single_row_dates_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_dates_df)

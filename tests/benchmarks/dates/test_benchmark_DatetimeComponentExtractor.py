"""Speed benchmarks for DatetimeComponentExtractor.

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
from tubular.dates import DatetimeComponentExtractor


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_dates_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # non null datetime to extract components from
    dates_dict = {
        "a": [datetime.datetime(1993, 9, 27, 14, 30, tzinfo=datetime.timezone.utc)]
    }

    df = dataframe_init_dispatch(dates_dict, library=library)

    df = nw.from_native(df)

    return df.with_columns(
        nw.col("a").cast(nw.Datetime(time_unit="us", time_zone="UTC"))
    )


def _fitted_transformer() -> DatetimeComponentExtractor:
    """Set up transformer instance ready to transform.

    This transformer does not fit, so it is ready after init.
    """
    return DatetimeComponentExtractor(columns=["a"], include=["hour", "day"])


def test_transform_single_row(benchmark, get_single_row_dates_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_dates_df)

"""Speed benchmarks for RenameColumnsTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.misc import RenameColumnsTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_misc_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # columns which will be renamed
    misc_dict = {"a": [5], "b": [2]}

    df = dataframe_init_dispatch(misc_dict, library=library)

    return nw.from_native(df)


def _fitted_transformer() -> RenameColumnsTransformer:
    """Set up transformer instance ready to transform.

    This transformer does not fit, so it is ready after init.
    """
    return RenameColumnsTransformer(
        columns=["a", "b"],
        new_column_names={"a": "new_a", "b": "new_b"},
    )


def test_transform_single_row(benchmark, get_single_row_misc_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_misc_df)

"""Speed benchmarks for MeanResponseTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.nominal import MeanResponseTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_nominal_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # categorical column to encode (no response column needed)
    nominal_dict = {"a": ["x"], "response": [1]}

    df = dataframe_init_dispatch(nominal_dict, library=library)

    return nw.from_native(df)


def _fitted_transformer() -> MeanResponseTransformer:
    """Set up transformer instance ready to transform.

    Fit attributes are set directly, instead of fitting on dummy data.
    """
    transformer = MeanResponseTransformer(columns=["a"])
    transformer.mappings = {"a": {"x": 0.5, "y": 0.2}}
    transformer.column_to_encoded_columns = {"a": ["a"]}
    transformer.return_dtypes = {"a": "Float32"}
    return transformer


def test_transform_single_row(benchmark, get_single_row_nominal_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_nominal_df)

"""Speed benchmarks for DifferenceTransformer.

Run with: pytest tests/benchmarks --benchmark-only

These need pytest-benchmark (``benchmark`` dependency group), so the main
test job ignores this directory; they run in the dedicated ``benchmark`` job
in .github/workflows/python-package.yml, which compares a PR against its base.
"""

import narwhals as nw
import numpy as np
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.numeric import DifferenceTransformer


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_single_row_numeric_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    # subtract one non null numeric column from another
    numeric_dict = {"a": [5], "b": [2]}

    df = dataframe_init_dispatch(numeric_dict, library=library)

    df = nw.from_native(df)

    return df.with_columns(nw.col("a").cast(nw.Float64), nw.col("b").cast(nw.Float64))


def _fitted_transformer() -> DifferenceTransformer:
    """Set up transformer instance ready to transform.

    This transformer does not fit, so it is ready after init.
    """
    return DifferenceTransformer(columns=["a", "b"])


def test_transform_single_row(benchmark, get_single_row_numeric_df):
    """Benchmark single row transform.

    (using exprs, as this is recommended fast approach).
    """
    transformer = _fitted_transformer()
    transform_exprs = transformer.get_transform_exprs()
    benchmark(transform_with_exprs, transform_exprs, get_single_row_numeric_df)


@pytest.fixture(scope="module", params=["pandas", "polars"])
def get_large_numeric_df(request):
    "Setup single row dataframe covering main cases for transform."

    library = request.param

    SEED = 42
    N_ROWS = 100

    rng = np.random.default_rng(SEED)
    NULL_FRACTION = 0.05
    data = {}
    for col in ("a", "b"):
        values = rng.normal(loc=10, scale=5, size=N_ROWS).tolist()
        null_mask = rng.random(N_ROWS) < NULL_FRACTION
        data[col] = [
            None if is_null else v for v, is_null in zip(values, null_mask, strict=True)
        ]

    return nw.from_native(dataframe_init_dispatch(data, library=library))


@pytest.mark.batch_benchmark
def test_transform_many_row(benchmark, get_single_row_numeric_df):
    """Benchmark many row transform.

    (using .transform, as this will generally be the case for fitting
    pipelines on larger data).
    """
    transformer = _fitted_transformer()
    benchmark(transformer.transform, get_single_row_numeric_df)

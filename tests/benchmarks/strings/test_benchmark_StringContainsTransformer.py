"""Speed benchmarks for StringContainsTransformer."""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.strings import StringContainsTransformer


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_transform_single_row(benchmark, library):
    """Benchmark checking for a literal substring in one row."""
    df = dataframe_init_dispatch({"text": ["hello world"]}, library=library)
    df = nw.from_native(df).with_columns(nw.col("text").cast(nw.String))
    transformer = StringContainsTransformer(columns=["text"], reference="world")

    benchmark(transform_with_exprs, transformer.get_transform_exprs(), df)

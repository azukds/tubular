"""Speed benchmarks for ExtractStringComponentsTransformer."""

import narwhals as nw
import pytest

from tests.benchmarks.utils import transform_with_exprs
from tests.utils import dataframe_init_dispatch
from tubular.strings import ExtractStringComponentsTransformer


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_transform_single_row(benchmark, library):
    """Benchmark extracting two string components from one row."""
    df = dataframe_init_dispatch({"text": ["hello-world"]}, library=library)
    if library == "pandas":
        df = df.convert_dtypes(dtype_backend="pyarrow")
    df = nw.from_native(df).with_columns(nw.col("text").cast(nw.String))
    transformer = ExtractStringComponentsTransformer(
        columns=["text"], by="-", return_n_components=2
    )

    benchmark(transform_with_exprs, transformer.get_transform_exprs(), df)

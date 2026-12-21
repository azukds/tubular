import narwhals as nw
import pandas as pd
import polars as pl
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from tubular.imputers import MeanImputer
from tubular.mapping import MappingTransformer
from tubular.numeric import OneDKmeansTransformer, RatioTransformer
from tubular.pipeline import apply_transform_exprs, gather_transform_exprs

FIT_DATA = {"a": [1, 15, 18, 25], "b": [6, 2, 7, 1], "c": [1, 2, 3, 4]}
SCORE_DATA = {"a": [1, None], "b": [None, 3], "c": [1, 2]}


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("impute", MeanImputer(columns=["a", "b"])),
            ("divide", RatioTransformer(columns=["b", "c"])),
        ],
    )


def _to_backend(data: dict, backend: str) -> pl.DataFrame | pd.DataFrame:
    df = pl.DataFrame(data)
    return df.to_pandas() if backend == "pandas" else df


class TestGatherTransformExprs:
    """Tests for gather_transform_exprs()."""

    def test_one_list_of_exprs_per_step(self):
        pipeline = _pipeline().fit(pl.DataFrame(FIT_DATA))

        exprs_list = gather_transform_exprs(pipeline)

        assert len(exprs_list) == len(pipeline.steps)
        assert all(isinstance(e, nw.Expr) for exprs in exprs_list for e in exprs)

    def test_nested_pipelines_flattened_in_order(self):
        df = pl.DataFrame(FIT_DATA)
        inner = Pipeline([("impute", MeanImputer(columns=["a", "b"]))])
        nested = Pipeline(
            [("inner", inner), ("divide", RatioTransformer(columns=["b", "c"]))]
        )
        nested.fit(df)

        flat = gather_transform_exprs(_pipeline().fit(df))
        nested_exprs = gather_transform_exprs(nested)

        assert len(nested_exprs) == len(flat)
        assert [len(e) for e in nested_exprs] == [len(e) for e in flat]

    def test_error_lists_steps_without_exprs(self):
        df = pl.DataFrame({**FIT_DATA, "d": [1.0, 2.0, 3.0, 4.0]})
        pipeline = Pipeline(
            [
                ("impute", MeanImputer(columns=["a"])),
                (
                    "kmeans",
                    OneDKmeansTransformer(
                        columns="d", new_column_name="d_k", n_clusters=2, n_init=1
                    ),
                ),
                ("map", MappingTransformer(mappings={"a": {1: 2}})),
            ],
        )
        pipeline.fit(df)

        with pytest.raises(TypeError, match=r"kmeans.*OneDKmeansTransformer"):
            gather_transform_exprs(pipeline)

    def test_error_for_unfitted_step(self):
        with pytest.raises(NotFittedError):
            gather_transform_exprs(_pipeline())


class TestApplyTransformExprs:
    """Tests for apply_transform_exprs()."""

    @pytest.mark.parametrize("backend", ["pandas", "polars"])
    def test_matches_pipeline_transform(self, backend):
        pipeline = _pipeline().fit(_to_backend(FIT_DATA, backend))
        row = _to_backend(SCORE_DATA, backend)

        expected = pipeline.transform(row)
        actual = apply_transform_exprs(row, gather_transform_exprs(pipeline))

        assert type(actual) is type(expected)
        if backend == "pandas":
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        else:
            assert actual.equals(expected)

    def test_narwhals_input_returns_narwhals(self):
        pipeline = _pipeline().fit(pl.DataFrame(FIT_DATA))
        row = nw.from_native(pl.DataFrame(SCORE_DATA))

        actual = apply_transform_exprs(row, gather_transform_exprs(pipeline))

        assert isinstance(actual, nw.DataFrame)

    def test_empty_exprs_list_returns_input_unchanged(self):
        row = pl.DataFrame(SCORE_DATA)

        assert apply_transform_exprs(row, []).equals(row)

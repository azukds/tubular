import copy

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.pipeline import Pipeline

from tubular.imputers import MeanImputer
from tubular.mapping import MappingTransformer
from tubular.misc import RenameColumnsTransformer
from tubular.pipeline import filter_pipeline_for_features


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "a": [1.0, 2.0, None, 4.0],
            "b": [5.0, None, 7.0, 8.0],
            "c": ["Y", "N", "Y", "N"],
        },
    )


@pytest.fixture
def pipeline(df):
    """rename a->a_new, impute a_new and b, map c: three independent branches
    plus a dependency chain (a -> a_new -> imputed a_new)."""
    pipe = Pipeline(
        [
            (
                "rename",
                RenameColumnsTransformer(
                    columns=["a"],
                    new_column_names={"a": "a_new"},
                ),
            ),
            ("impute", MeanImputer(columns=["a_new", "b"])),
            (
                "map",
                MappingTransformer(
                    mappings={"c": {"Y": 1, "N": 0}},
                    return_dtypes={"c": "Int8"},
                ),
            ),
        ],
    )
    pipe.fit(df)
    return pipe


@pytest.fixture
def chained_pipeline(df):
    """rename a->a_new, rename a_new->a_final, impute a_final.

    a_new is never requested directly, it is only needed because a_final depends
    on it, so keeping the first rename relies on dependencies being followed back.
    """
    pipe = Pipeline(
        [
            (
                "rename_1",
                RenameColumnsTransformer(
                    columns=["a"],
                    new_column_names={"a": "a_new"},
                ),
            ),
            (
                "rename_2",
                RenameColumnsTransformer(
                    columns=["a_new"],
                    new_column_names={"a_new": "a_final"},
                ),
            ),
            ("impute", MeanImputer(columns=["a_final"])),
        ],
    )
    pipe.fit(df)
    return pipe


class TestFilterPipelineForFeatures:
    def test_does_not_mutate_original_pipeline(self, pipeline):
        before = copy.deepcopy(pipeline)

        filter_pipeline_for_features(pipeline, ["b"])

        for (_, orig), (_, saved) in zip(pipeline.steps, before.steps, strict=True):
            assert orig.__dict__ == saved.__dict__

    def test_follows_dependency_chain_back_through_steps(self, chained_pipeline):
        """a_final is needed -> rename_2 needed -> a_new needed -> rename_1 needed.

        a_new is not requested, so rename_1 is only kept if inputs of needed
        steps are themselves treated as needed.
        """
        filtered = filter_pipeline_for_features(chained_pipeline, ["a_final"])

        assert [name for name, _ in filtered.steps] == [
            "rename_1",
            "rename_2",
            "impute",
        ]

    def test_narrows_step_to_needed_columns(self, pipeline):
        filtered = filter_pipeline_for_features(pipeline, ["b"])

        impute = dict(filtered.steps)["impute"]
        assert impute.columns == ["b"]

    @pytest.mark.parametrize(
        "features",
        [["b"], ["c"], ["a_new"], ["b", "c"], ["a_new", "b", "c"]],
    )
    def test_filtered_output_matches_full_pipeline(self, pipeline, df, features):
        """End-to-end equivalence: requested features are identical."""
        filtered = filter_pipeline_for_features(pipeline, features)

        expected = pipeline.transform(df).select(features)
        actual = filtered.transform(df).select(features)

        assert_frame_equal(expected, actual)

    def test_filtered_output_matches_full_pipeline_for_chain(
        self, chained_pipeline, df
    ):
        filtered = filter_pipeline_for_features(chained_pipeline, ["a_final"])

        expected = chained_pipeline.transform(df).select("a_final")
        actual = filtered.transform(df).select("a_final")

        assert_frame_equal(expected, actual)

    def test_untouched_feature_passes_through(self, pipeline, df):
        """A feature no step produces is assumed to be a raw input column, and
        needs no engineering, so is still valid to request."""
        filtered = filter_pipeline_for_features(pipeline, ["does_not_exist"])

        # all steps dropped, pipeline is a no-op
        assert [name for name, _ in filtered.steps] == ["passthrough"]
        assert_frame_equal(filtered.fit_transform(df), df)

    def test_untouched_feature_alongside_engineered_feature(self, pipeline, df):
        filtered = filter_pipeline_for_features(pipeline, ["c", "does_not_exist"])

        assert [name for name, _ in filtered.steps] == ["map"]
        assert "c" in filtered.transform(df).columns

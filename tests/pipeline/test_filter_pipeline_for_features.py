import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tubular.imputers import MeanImputer
from tubular.mapping import MappingTransformer
from tubular.misc import RenameColumnsTransformer
from tubular.numeric import DifferenceTransformer
from tubular.pipeline import (
    dump_pipeline_to_json,
    filter_pipeline_for_features,
    load_pipeline_from_json,
)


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
    def test_original_pipeline_untouched(self, pipeline, df):
        """Filtered steps are copies, and filtering leaves the original as it was.

        ["b", "c"] keeps impute and map, and narrows impute from
        ["a_new", "b"] to ["b"], so mutating the original would be visible.
        """
        columns_before = {name: step.columns for name, step in pipeline.steps}
        output_before = pipeline.transform(df)

        filtered = filter_pipeline_for_features(pipeline, ["b", "c"])

        original_steps = dict(pipeline.steps)
        for name, step in filtered.steps:
            assert step is not original_steps[name]

        assert [name for name, _ in pipeline.steps] == ["rename", "impute", "map"]
        assert {name: step.columns for name, step in pipeline.steps} == columns_before
        assert_frame_equal(pipeline.transform(df), output_before)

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

    @pytest.mark.parametrize(
        ("features", "expected_steps", "expected_impute_columns"),
        [
            (["b"], ["impute"], ["b"]),
            (["c"], ["map"], None),
            (["a_new"], ["rename", "impute"], ["a_new"]),
            (["b", "c"], ["impute", "map"], ["b"]),
            (["a_new", "b", "c"], ["rename", "impute", "map"], ["a_new", "b"]),
        ],
    )
    def test_unneeded_steps_dropped_and_kept_steps_narrowed_in_order(
        self,
        pipeline,
        features,
        expected_steps,
        expected_impute_columns,
    ):
        """Unneeded steps are removed, step order is kept, and impute (the only
        step with several outputs) is narrowed to just the needed columns."""
        filtered = filter_pipeline_for_features(pipeline, features)

        assert [name for name, _ in filtered.steps] == expected_steps
        if expected_impute_columns is not None:
            assert dict(filtered.steps)["impute"].columns == expected_impute_columns

    @pytest.mark.parametrize("features", [["b"], ["c"], ["a_new", "c"]])
    def test_filtered_output_has_no_unrequested_engineered_columns(
        self,
        pipeline,
        df,
        features,
    ):
        """Dropped steps must not still run, so output is raw columns + features."""
        filtered = filter_pipeline_for_features(pipeline, features)

        output_columns = set(filtered.transform(df).columns)
        full_columns = set(pipeline.transform(df).columns)
        unrequested_engineered = (full_columns - set(df.columns)) - set(features)

        assert output_columns.isdisjoint(unrequested_engineered)


class TestFilterPipelineMultiOutputStep:
    """Single step producing several outputs, to exercise narrowing logic."""

    @pytest.fixture
    def multi_df(self):
        return pl.DataFrame(
            {
                "a": [1.0, None, 3.0],
                "b": [4.0, 5.0, None],
                "c": [None, 8.0, 9.0],
            },
        )

    @pytest.fixture
    def multi_pipeline(self, multi_df):
        pipe = Pipeline([("impute", MeanImputer(columns=["a", "b", "c"]))])
        pipe.fit(multi_df)
        return pipe

    @pytest.mark.parametrize(
        ("features", "expected_columns"),
        [
            (["a"], ["a"]),
            (["a", "b"], ["a", "b"]),
            (["c", "a"], ["a", "c"]),  # request order must not matter
            (["a", "b", "c"], ["a", "b", "c"]),
            (["a", "a"], ["a"]),  # duplicates collapse
        ],
    )
    def test_step_narrowed_to_exactly_requested_outputs(
        self,
        multi_pipeline,
        features,
        expected_columns,
    ):
        filtered = filter_pipeline_for_features(multi_pipeline, features)

        assert dict(filtered.steps)["impute"].columns == expected_columns

    @pytest.mark.parametrize(
        "features",
        [["a"], ["a", "b"], ["b", "c"], ["a", "b", "c"]],
    )
    def test_multi_output_equivalence(self, multi_pipeline, multi_df, features):
        filtered = filter_pipeline_for_features(multi_pipeline, features)

        assert_frame_equal(
            multi_pipeline.transform(multi_df).select(features),
            filtered.transform(multi_df).select(features),
        )

    def test_shared_upstream_step_kept_once(self, df):
        """Two features depending on one rename keep that single step."""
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
            ],
        )
        pipe.fit(df)

        filtered = filter_pipeline_for_features(pipe, ["a_new", "b"])

        assert [name for name, _ in filtered.steps] == ["rename", "impute"]


class TestFilterPipelineEdgeCases:
    def test_empty_features_gives_noop_pipeline(self, pipeline, df):
        filtered = filter_pipeline_for_features(pipeline, [])

        assert [name for name, _ in filtered.steps] == ["passthrough"]
        assert_frame_equal(filtered.fit_transform(df), df)

    @pytest.mark.parametrize("noop", ["passthrough", None])
    def test_sklearn_noop_steps_are_dropped(self, df, noop):
        """sklearn allows steps to be None or "passthrough", which do nothing."""
        pipe = Pipeline(
            [
                ("skip_1", noop),
                ("impute", MeanImputer(columns=["a", "b"])),
                ("skip_2", noop),
            ],
        ).fit(df)

        filtered = filter_pipeline_for_features(pipe, ["a"])

        assert [name for name, _ in filtered.steps] == ["impute"]
        assert dict(filtered.steps)["impute"].columns == ["a"]

    def test_only_sklearn_noop_steps_gives_noop_pipeline(self, df):
        pipe = Pipeline([("skip_1", "passthrough"), ("skip_2", None)]).fit(df)

        filtered = filter_pipeline_for_features(pipe, ["a"])

        assert [name for name, _ in filtered.steps] == ["passthrough"]
        assert_frame_equal(filtered.transform(df), df)

    def test_noop_pipeline_survives_json_round_trip(self, pipeline, df):
        """The passthrough used when no engineering is needed must be jsonable."""
        filtered = filter_pipeline_for_features(pipeline, ["does_not_exist"])

        loaded = load_pipeline_from_json(dump_pipeline_to_json(filtered))

        assert [name for name, _ in loaded.steps] == ["passthrough"]
        assert_frame_equal(loaded.transform(df), df)

    def test_pipeline_loaded_from_json_can_be_filtered_but_not_reexported(
        self,
        pipeline,
        df,
    ):
        """transformers rebuilt from json only support
        transform, so a filtered loaded pipeline can transform but not be dumped."""
        loaded = load_pipeline_from_json(dump_pipeline_to_json(pipeline))

        filtered = filter_pipeline_for_features(loaded, ["b"])

        assert_frame_equal(
            filtered.transform(df).select("b"),
            pipeline.transform(df).select("b"),
        )
        with pytest.raises(RuntimeError, match="reconstructed from json"):
            dump_pipeline_to_json(filtered)

    def test_unfitted_pipeline_raises(self):
        unfitted = Pipeline([("impute", MeanImputer(columns=["a", "b"]))])

        with pytest.raises(NotFittedError):
            filter_pipeline_for_features(unfitted, ["a"])

    def test_step_without_lineage_raises(self):
        """Non-tubular steps have no get_features_out_lineage."""
        pipe = Pipeline([("scale", StandardScaler())])

        with pytest.raises(AttributeError, match="get_features_out_lineage"):
            filter_pipeline_for_features(pipe, ["a"])

    def test_shared_transformer_instance_raises(self, df):
        """Steps sharing an instance would be narrowed together, so is rejected."""
        shared = MeanImputer(columns=["a", "b"])
        pipe = Pipeline([("first", shared), ("second", shared)]).fit(df)

        with pytest.raises(ValueError, match="'first' and 'second' share the same"):
            filter_pipeline_for_features(pipe, ["a"])

    def test_overwritten_feature_drops_earlier_producer(self):
        """If a later step overwrites a feature without reading it, the earlier
        step producing it is not needed."""
        numeric_df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0], "c": [7.0, 9.0]})
        pipe = Pipeline(
            [
                ("first", DifferenceTransformer(columns=["a", "b"])),
                ("second", DifferenceTransformer(columns=["a", "b"])),
            ],
        ).fit(numeric_df)

        filtered = filter_pipeline_for_features(pipe, ["a_minus_b"])

        assert [name for name, _ in filtered.steps] == ["second"]

    def test_feature_read_before_overwrite_keeps_earlier_producer(self):
        """a_minus_b is overwritten by 'third', but 'second' reads the earlier
        a_minus_b to make a_minus_b_minus_c, so 'first' is still needed."""
        numeric_df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0], "c": [7.0, 9.0]})
        pipe = Pipeline(
            [
                ("first", DifferenceTransformer(columns=["a", "b"])),
                ("second", DifferenceTransformer(columns=["a_minus_b", "c"])),
                ("third", DifferenceTransformer(columns=["a", "b"])),
            ],
        ).fit(numeric_df)

        filtered = filter_pipeline_for_features(
            pipe,
            ["a_minus_b", "a_minus_b_minus_c"],
        )

        assert [name for name, _ in filtered.steps] == ["first", "second", "third"]

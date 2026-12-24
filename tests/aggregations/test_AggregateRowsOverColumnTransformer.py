import copy

import narwhals as nw
import pytest
from beartype.roar import BeartypeCallHintParamViolation

from tests import utils as u
from tests.aggregations.test_BaseAggregationTransformer import (
    TestBaseAggregationTransformerInit,
    TestBaseAggregationTransformerTransform,
)
from tests.base_tests import (
    EmptyColumnsFitTransformPassTests,
    OtherBaseBehaviourTests,
)
from tests.test_data import create_aggregate_over_rows_test_df
from tubular.aggregations import AggregateRowsOverColumnTransformer


class TestAggregateRowsOverColumnTransformerInit(TestBaseAggregationTransformerInit):
    """Tests for init method in AggregateRowsOverColumnTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "AggregateRowsOverColumnTransformer"

    @pytest.mark.parametrize("key", [0, ["a"], {"a": 10}, None])
    def test_key_arg_errors(
        self,
        key,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        args = minimal_attribute_dict[self.transformer_name].copy()
        args["key"] = key
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):  # Adjust to expect BeartypeCallHintParamViolation
            uninitialized_transformers[self.transformer_name](**args)


class TestAggregateRowsOverColumnTransformerTransform(
    TestBaseAggregationTransformerTransform,
):
    """Tests for transform method in AggregateRowsOverColumnTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "AggregateRowsOverColumnTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_invalid_key_error(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        lazy,
        from_json,
    ):
        """Test that an error is raised if the key column is not found."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["columns"] = ["a", "b"]
        args["aggregations"] = ["min", "max"]
        args["key"] = "missing_key"

        df = create_aggregate_over_rows_test_df(library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        transformer = u._handle_from_json(transformer, from_json)

        with pytest.raises(
            ValueError,
            match=f"key '{args['key']}' not found in dataframe columns",
        ):
            transformer.transform(u._convert_to_lazy(df, lazy))

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("aggregations", "expected_data"),
        [
            # Test cases for "min", "max", "mean", "median", "sum", and "count"
            (
                ["min", "max", "mean", "median", "count", "sum"],
                {
                    "a": [1, 2, 3, 4, 8],
                    "b": [2, 3, 4, 5, 9],
                    "c": [True, True, False, False, True],
                    "d": ["A", "B", "A", "B", "A"],
                    "a_min": [1, 2, 1, 2, 1],
                    "a_max": [8, 4, 8, 4, 8],
                    "a_mean": [4.0, 3.0, 4.0, 3.0, 4.0],
                    "a_median": [3.0, 3.0, 3.0, 3.0, 3.0],
                    "a_count": [3, 2, 3, 2, 3],
                    "a_sum": [12, 6, 12, 6, 12],
                    "b_min": [2, 3, 2, 3, 2],
                    "b_max": [9, 5, 9, 5, 9],
                    "b_mean": [5.0, 4.0, 5.0, 4.0, 5.0],
                    "b_median": [4.0, 4.0, 4.0, 4.0, 4.0],
                    "b_count": [3, 2, 3, 2, 3],
                    "b_sum": [15, 8, 15, 8, 15],
                    "c_min": [False, False, False, False, False],
                    "c_max": [True, True, True, True, True],
                    "c_mean": [2 / 3, 0.5, 2 / 3, 0.5, 2 / 3],
                    "c_median": [1.0, 0.5, 1.0, 0.5, 1.0],
                    "c_count": [3, 2, 3, 2, 3],
                    "c_sum": [2, 1, 2, 1, 2],
                },
            ),
        ],
    )
    def test_transform_basic_case_outputs(
        self,
        library,
        aggregations,
        expected_data,
        minimal_attribute_dict,
        uninitialized_transformers,
        from_json,
        lazy,
    ):
        """Test transform method aggregates rows correctly."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["columns"] = ["a", "b", "c"]
        args["aggregations"] = aggregations
        args["key"] = "d"

        df = create_aggregate_over_rows_test_df(library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        transformer = u._handle_from_json(transformer, from_json)

        if u._check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformed_df = transformer.transform(u._convert_to_lazy(df, lazy))

        # Create expected DataFrame using the library parameter
        expected_df = u.dataframe_init_dispatch(expected_data, library)

        # Polars uses efficient types which differ from pandas here we do convert.
        # The transformer remains abstract, but tests can be specific
        if library == "polars":
            expected_df = nw.from_native(expected_df)
            expected_df = expected_df.with_columns(
                [
                    nw.col("a_count").cast(nw.UInt32),
                    nw.col("b_count").cast(nw.UInt32),
                    nw.col("c_count").cast(nw.UInt32),
                    nw.col("c_sum").cast(nw.UInt32),
                ],
            ).to_native()

        # Compare the transformed DataFrame with the expected DataFrame using the dispatch function
        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_single_row(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        lazy,
        from_json,
    ):
        """Test transform method with a single-row DataFrame."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["columns"] = ["a", "b", "c"]
        args["aggregations"] = ["min", "max", "mean", "median", "count", "sum"]
        args["key"] = "d"

        # Create a single-row DataFrame
        single_row_df_dict = {
            "a": [None],
            "b": [2],
            "c": [False],
            "d": ["A"],
        }
        single_row_df = u.dataframe_init_dispatch(single_row_df_dict, library)

        # ensure none column is numeric type
        single_row_df = (
            nw.from_native(single_row_df)
            .with_columns(
                nw.col("a").cast(nw.Float64),
            )
            .to_native()
        )

        transformer = uninitialized_transformers[self.transformer_name](**args)

        transformer = u._handle_from_json(transformer, from_json)

        if u._check_if_skip_test(
            transformer, single_row_df, lazy=lazy, from_json=from_json
        ):
            return

        transformed_df = transformer.transform(u._convert_to_lazy(single_row_df, lazy))

        # Expected output for a single-row DataFrame
        expected_data = {
            "a": [None],
            "b": [2],
            "c": [False],
            "d": ["A"],
            "a_min": [None],
            "a_max": [None],
            "a_mean": [None],
            "a_median": [None],
            "a_count": [0],
            "a_sum": [0],
            "b_min": [2],
            "b_max": [2],
            "b_mean": [2.0],
            "b_median": [2.0],
            "b_count": [1],
            "b_sum": [2],
            "c_min": [False],
            "c_max": [False],
            "c_mean": [0.0],
            "c_median": [0.0],
            "c_count": [1],
            "c_sum": [0],
        }
        expected_df = u.dataframe_init_dispatch(expected_data, library)
        # ensure none columns are numeric type
        expected_df = (
            nw.from_native(expected_df)
            .with_columns(
                nw.col(col).cast(nw.Float64)
                for col in ["a", "a_min", "a_max", "a_mean", "a_median", "a_sum"]
            )
            .to_native()
        )

        # Polars uses efficient types which differ from pandas here we do convert.
        # The transformer remains abstract, but tests can be specific
        if library == "polars":
            expected_df = nw.from_native(expected_df)
            expected_df = expected_df.with_columns(
                *[
                    # counts in polars are set to unsigned int
                    nw.col(col).cast(nw.UInt32)
                    for col in ["a_count", "b_count", "c_count", "c_sum"]
                ],
            ).to_native()

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_with_nulls(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        lazy,
        from_json,
    ):
        """Test transform method with null values in the DataFrame."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["columns"] = ["a", "b", "c"]
        args["aggregations"] = ["min", "max", "mean", "median", "count", "sum"]
        args["key"] = "d"

        # Create a DataFrame with null values
        df_with_nulls_dict = {
            "a": [1, None, 3, None, 8],
            "b": [None, 3, None, 5, 9],
            "c": [None, True, True, None, False],
            "d": ["A", "B", "A", "B", "A"],
        }
        df_with_nulls = u.dataframe_init_dispatch(df_with_nulls_dict, library)
        df_with_nulls = nw.to_native(
            nw.maybe_convert_dtypes(nw.from_native(df_with_nulls))
        )

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if u._check_if_skip_test(
            transformer, df_with_nulls, lazy=lazy, from_json=from_json
        ):
            return

        transformer = u._handle_from_json(transformer, from_json)

        transformed_df = transformer.transform(u._convert_to_lazy(df_with_nulls, lazy))

        # Expected output for a DataFrame with null values
        expected_data = {
            "a": [1, None, 3, None, 8],
            "b": [None, 3, None, 5, 9],
            "c": [None, True, True, None, False],
            "d": ["A", "B", "A", "B", "A"],
            "a_min": [1, None, 1, None, 1],
            "a_max": [8, None, 8, None, 8],
            "a_mean": [4.0, None, 4.0, None, 4.0],
            "a_median": [3.0, None, 3.0, None, 3.0],
            "a_count": [3, 0, 3, 0, 3],
            "a_sum": [12.0, 0.0, 12.0, 0.0, 12.0],
            "b_min": [9.0, 3.0, 9.0, 3.0, 9.0],
            "b_max": [9.0, 5.0, 9.0, 5.0, 9.0],
            "b_mean": [9.0, 4.0, 9.0, 4.0, 9.0],
            "b_median": [9.0, 4.0, 9.0, 4.0, 9.0],
            "b_count": [1, 2, 1, 2, 1],
            "b_sum": [9.0, 8.0, 9.0, 8.0, 9.0],
            "c_min": [False, True, False, True, False],
            "c_max": [True, True, True, True, True],
            "c_mean": [0.5, 1.0, 0.5, 1.0, 0.5],
            "c_median": [0.5, 1.0, 0.5, 1.0, 0.5],
            "c_count": [2, 1, 2, 1, 2],
            "c_sum": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
        expected_df = u.dataframe_init_dispatch(expected_data, library)
        expected_df = nw.to_native(nw.maybe_convert_dtypes(nw.from_native(expected_df)))

        # Polars uses efficient types which differ from pandas here we do convert.
        # The transformer remains abstract, but tests can be specific
        if library == "polars":
            expected_df = nw.from_native(expected_df)
            expected_df = expected_df.with_columns(
                [
                    nw.col("a_count").cast(nw.UInt32),
                    nw.col("b_count").cast(nw.UInt32),
                    nw.col("c_count").cast(nw.UInt32),
                    nw.col("c_sum").cast(nw.UInt32),
                ],
            ).to_native()
        # Pandas convert_dtypes can infer nullable ints for whole-number means/medians.
        # Keep these as floats to match aggregation outputs.
        else:
            expected_df = (
                nw.from_native(expected_df)
                .with_columns(
                    nw.col(col).cast(nw.Float64)
                    for col in [
                        "a_mean",
                        "a_median",
                        "b_mean",
                        "b_median",
                        "c_mean",
                        "c_median",
                    ]
                )
                .to_native()
            )

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )


class TestOtherBaseBehaviour(
    OtherBaseBehaviourTests,
    EmptyColumnsFitTransformPassTests,
):
    """
    Class to run tests for AggregateRowsOverColumnTransformer outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "AggregateRowsOverColumnTransformer"


class TestLineageAndSelect:
    """Tests that lineage includes the key column and select keeps it usable."""

    def test_lineage_includes_key(self):
        transformer = AggregateRowsOverColumnTransformer(
            columns=["a", "c"],
            aggregations=["min", "max"],
            key="b",
        )

        assert transformer.get_features_out_lineage() == {
            "a_min": ["a", "b"],
            "a_max": ["a", "b"],
            "c_min": ["c", "b"],
            "c_max": ["c", "b"],
        }

    def test_select_keeps_only_needed_columns_and_key(self):
        transformer = AggregateRowsOverColumnTransformer(
            columns=["a", "c"],
            aggregations=["min", "max"],
            key="b",
        )

        transformer.select(["a_min"])

        assert transformer.columns == ["a"]
        assert transformer.aggregations == ["min"]
        assert transformer.key == "b"

    def test_select_does_not_keep_key_as_aggregated_column(self):
        """key appears in lineage, but should not be kept as a column unless selected."""
        transformer = AggregateRowsOverColumnTransformer(
            columns=["a", "c"],
            aggregations=["min"],
            key="c",
        )

        transformer.select(["a_min"])

        assert transformer.columns == ["a"]

import copy

import narwhals as nw
import numpy as np
import pandas as pd
import pytest
from beartype.roar import BeartypeCallHintParamViolation

from tests import utils as u
from tests.base_tests import (
    ColumnStrListInitTests,
    EmptyColumnsFailTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
)
from tubular.functions.comparison import ConditionEnum


def create_compare_test_df(library="pandas"):
    """Create a test dataframe for CompareTwoColumnsTransformer tests."""
    df_dict = {
        "a": [1, 2, 3, None, 4],
        "b": [3, 2, 1, 5, None],
    }

    df = u.dataframe_init_dispatch(df_dict, library=library)
    # in pandas 3, nones aren't auto converted to nans, so do it here
    # to match old behaviour on numeric fields
    if library == "pandas":
        df["a"] = df["a"].astype(np.float64)
        df["b"] = df["b"].astype(np.float64)

    return df


def create_compare_str_test_df(library="pandas"):
    """Create a string test dataframe for CompareTwoColumnsTransformer tests."""
    df_dict = {
        "a": ["apple", "banana", "cherry", None, "date"],
        "b": ["cherry", "banana", "apple", "egg", None],
    }

    return u.dataframe_init_dispatch(df_dict, library=library)


class TestCompareTwoColumnsTransformerInit(
    ColumnStrListInitTests, EmptyColumnsFailTests
):
    """Tests for the initialization of CompareTwoColumnsTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "CompareTwoColumnsTransformer"

    @pytest.mark.parametrize(
        "condition",
        [
            None,
            123,
            "invalid_condition",
        ],
    )
    def test_errors_if_invalid_condition(
        self,
        condition,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        args = minimal_attribute_dict[self.transformer_name].copy()
        args["condition"] = condition
        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](**args)


class TestCompareTwoColumnsTransformerTransform(GenericTransformTests):
    """Tests for the transform method of CompareTwoColumnsTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "CompareTwoColumnsTransformer"

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_transform_raises_error_on_unsupported_column_type(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test transform method raises TypeError if columns are not numeric or string."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = ConditionEnum.GREATER_THAN.value

        # DataFrame with unsupported (boolean) types
        df_dict = {
            "a": [True, False, True],  # Boolean type
            "b": [False, False, True],  # Boolean type
        }
        df = u.dataframe_init_dispatch(df_dict, library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        with pytest.raises(
            TypeError,
            match=r"Columns must both be numeric or both be string",
        ):
            transformer.transform(df)

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_transform_raises_error_on_mixed_column_types(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test transform method raises TypeError if columns have mixed types."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = ConditionEnum.LESS_THAN.value

        # Create a DataFrame with mixed types
        df_dict = {
            "a": [1, 2, 3],  # Int type
            "b": ["a", "b", "c"],  # String type
        }
        df = u.dataframe_init_dispatch(df_dict, library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        with pytest.raises(
            TypeError,
            match=r"Columns must both be numeric or both be string",
        ):
            transformer.transform(df)

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        ("condition", "expected_result"),
        [
            (ConditionEnum.GREATER_THAN, [False, False, True, None, None]),
            (ConditionEnum.LESS_THAN, [True, False, False, None, None]),
            (ConditionEnum.EQUAL_TO, [False, True, False, None, None]),
            (ConditionEnum.NOT_EQUAL_TO, [True, False, True, None, None]),
        ],
    )
    def test_transform_basic_case_outputs(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        from_json,
        lazy,
        condition,
        expected_result,
    ):
        """Test transform method performs comparison correctly."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = condition.value

        df = create_compare_test_df(library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if u._check_if_skip_test(transformer, df, lazy, from_json):
            return

        # Handle JSON serialization/deserialization
        transformer = u._handle_from_json(transformer, from_json)
        transformed_df = transformer.transform(u._convert_to_lazy(df, lazy))

        # in pandas 3, nones aren't auto converted to nans, so do it here
        # to match old behaviour on numeric fields
        if library == "pandas":
            expected_result = [
                value if not pd.isna(value) else np.nan for value in expected_result
            ]
        df_nw = nw.from_native(df).clone()
        expected_df = df_nw.with_columns(
            nw.new_series(
                name=f"a{condition.value}b", values=expected_result, backend=library
            )
        ).to_native()

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        ("condition", "a_value", "b_value", "expected_result"),
        [
            (ConditionEnum.GREATER_THAN, 1, 3, [False]),
            (ConditionEnum.LESS_THAN, 1, 3, [True]),
            (ConditionEnum.EQUAL_TO, 1, 1, [True]),
            (ConditionEnum.NOT_EQUAL_TO, 1, 1, [False]),
        ],
    )
    def test_single_row(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        from_json,
        lazy,
        condition,
        a_value,
        b_value,
        expected_result,
    ):
        """Test transform method performs comparison correctly on single-row inputs."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = condition.value

        # Create a single-row dataframe
        df_dict = {"a": [a_value], "b": [b_value]}
        df = u.dataframe_init_dispatch(df_dict, library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if u._check_if_skip_test(transformer, df, lazy, from_json):
            return

        # Handle JSON serialization/deserialization
        transformer = u._handle_from_json(transformer, from_json)
        transformed_df = transformer.transform(u._convert_to_lazy(df, lazy))

        # Expected output for single-row comparison
        expected_data = {
            "a": [a_value],
            "b": [b_value],
            f"a{condition.value}b": expected_result,
        }
        expected_df = u.dataframe_init_dispatch(expected_data, library)

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        ("condition", "expected_result"),
        [
            (ConditionEnum.GREATER_THAN, [False, False, True, None, None]),
            (ConditionEnum.LESS_THAN, [True, False, False, None, None]),
            (ConditionEnum.EQUAL_TO, [False, True, False, None, None]),
            (ConditionEnum.NOT_EQUAL_TO, [True, False, True, None, None]),
        ],
    )
    def test_transform_string_columns(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        from_json,
        lazy,
        condition,
        expected_result,
    ):
        """Test transform method compares string columns correctly."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = condition.value

        df = create_compare_str_test_df(library=library)

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if u._check_if_skip_test(transformer, df, lazy, from_json):
            return

        # Handle JSON serialization/deserialization
        transformer = u._handle_from_json(transformer, from_json)
        transformed_df = transformer.transform(u._convert_to_lazy(df, lazy))

        # in pandas, nulls in the boolean output are nans
        if library == "pandas":
            expected_result = [
                value if not pd.isna(value) else np.nan for value in expected_result
            ]
        df_nw = nw.from_native(df).clone()
        expected_df = df_nw.with_columns(
            nw.new_series(
                name=f"a{condition.value}b", values=expected_result, backend=library
            )
        ).to_native()

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        ("condition", "a_value", "b_value", "expected_result"),
        [
            (ConditionEnum.GREATER_THAN, "a", "b", [False]),
            (ConditionEnum.LESS_THAN, "a", "b", [True]),
            (ConditionEnum.EQUAL_TO, "a", "a", [True]),
            (ConditionEnum.NOT_EQUAL_TO, "a", "a", [False]),
            # null inputs propagate to a null comparison result
            (ConditionEnum.GREATER_THAN, None, "b", [None]),
            (ConditionEnum.LESS_THAN, "a", None, [None]),
            (ConditionEnum.EQUAL_TO, None, None, [None]),
            (ConditionEnum.NOT_EQUAL_TO, None, None, [None]),
        ],
    )
    def test_single_row_string_columns(
        self,
        library,
        minimal_attribute_dict,
        uninitialized_transformers,
        from_json,
        lazy,
        condition,
        a_value,
        b_value,
        expected_result,
    ):
        """Test transform method performs string comparison on single-row inputs."""
        args = copy.deepcopy(minimal_attribute_dict[self.transformer_name])
        args["condition"] = condition.value

        df_dict = {"a": [a_value], "b": [b_value]}
        df = u.dataframe_init_dispatch(df_dict, library=library)
        # single-row all-None infers as unknown type so cast explicitly
        df = (
            nw.from_native(df)
            .with_columns(nw.col("a", "b").cast(nw.String))
            .to_native()
        )

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if u._check_if_skip_test(transformer, df, lazy, from_json):
            return

        # Handle JSON serialization/deserialization
        transformer = u._handle_from_json(transformer, from_json)
        transformed_df = transformer.transform(u._convert_to_lazy(df, lazy))

        # in pandas, nulls in the boolean output are nans (with object dtype
        # when all values are null); in polars, an all-null single row would
        # otherwise be inferred as Null dtype
        if library == "pandas":
            expected_result = [
                value if not pd.isna(value) else np.nan for value in expected_result
            ]
            series_kwargs = (
                {"dtype": nw.Object} if all(pd.isna(expected_result)) else {}
            )
        else:
            series_kwargs = {"dtype": nw.Boolean}
        df_nw = nw.from_native(df).clone()
        expected_df = df_nw.with_columns(
            nw.new_series(
                name=f"a{condition.value}b",
                values=expected_result,
                backend=library,
                **series_kwargs,
            )
        ).to_native()

        u.assert_frame_equal_dispatch(
            u._collect_frame(transformed_df, lazy),
            expected_df,
        )


class TestOtherBaseBehaviour(OtherBaseBehaviourTests):
    """
    Class to run tests for CompareTwoColumnsTransformer outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "CompareTwoColumnsTransformer"

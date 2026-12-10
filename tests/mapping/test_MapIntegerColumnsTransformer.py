import json
import re

import narwhals as nw
import pytest

from tests.base_tests import (
    EmptyMappingsFitTransformPassTests,
    GenericFitTests,
    OtherBaseBehaviourTests,
)
from tests.mapping.test_BaseMappingTransformer import (
    BaseMappingTransformerInitTests,
    BaseMappingTransformerTransformTests,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
    dataframe_init_dispatch,
)
from tubular.mapping import MapIntegerColumnsTransformer


class TestInit(BaseMappingTransformerInitTests):
    """Tests for transformer.init()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapIntegerColumnsTransformer"


class TestFit(GenericFitTests):
    """Tests for transformer.fit()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapIntegerColumnsTransformer"


class TestTransform(BaseMappingTransformerTransformTests):
    """Tests for transformer.transform()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapIntegerColumnsTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "library",
        ["pandas", "polars"],
    )
    def test_expected_output(
        self,
        library,
        lazy,
        from_json,
    ):
        """Test outputs."""

        # try and cover all different cases:
        # - different end types
        # - nulls handled/unhandled
        # - values mapped to null
        mapping = {
            # int case
            # - leave one value unmapped
            "a": {1: 2, 10: 1, -5: 5, -1: -1},
            # float case
            # - map value to None
            # - leave value unmapped
            "b": {1: 2.0, -5: None, -1: None, 0: 1},
            # string case
            # - value mapped to None
            "d": {1: "one", 10: "ten", -5: "minus five", 0: None},
            # categorical case
            # - value mapped to None
            "f": {1: "one", 10: "ten", -5: "minus five", 0: None},
            # bool case
            # - value mapped to None
            "h": {1: True, 10: True, -5: False, -1: False, 0: None},
        }

        return_dtypes = {
            "a": "Int64",
            "b": "Float64",
            "c": "Float64",
            "d": "String",
            "e": "String",
            "f": "Categorical",
            "g": "Categorical",
            "h": "Boolean",
            "i": "Boolean",
        }

        values = [1, 10, -5, -1, 0]
        columns = return_dtypes.keys()
        input_dict = dict.fromkeys(columns, values)

        output_dict = {
            "a": [0, 1, 1],
            "b": [None, 1.0, None],
            "c": [0.0, 1.0, 0.0],
            "d": [None, "yes", None],
            "e": ["yes", "hello", "None"],
            "f": [None, "no", None],
            "g": ["yes", "hello", "None"],
            "h": [None, True, None],
            "i": [False, True, False],
        }

        df = dataframe_init_dispatch(input_dict, library)

        expected = dataframe_init_dispatch(
            dataframe_dict=output_dict,
            library=library,
        )

        expected = nw.from_native(expected)

        for col, value in return_dtypes.items():
            if value == "Categorical":
                expected = expected.with_columns(nw.col(col).cast(nw.Categorical))

        expected = expected.to_native()

        transformer = MapIntegerColumnsTransformer(
            mappings=mapping, return_dtypes=return_dtypes
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(expected, _collect_frame(df_transformed, lazy=lazy))

        # also check single rows
        df = nw.from_native(df)
        expected = nw.from_native(expected)
        if library == "pandas":
            cat_cols = [
                col for col in return_dtypes if return_dtypes[col] == "Categorical"
            ]
        for i in range(len(df)):
            df_transformed_row = transformer.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy=lazy)
            )
            df_expected_row = expected[[i]].to_native()

            if library == "pandas":
                # pandas categorical type has info on values, so
                # update single row categorical types to forget unseen values
                for col in cat_cols:
                    df_expected_row[col] = df_transformed_row[col].astype("category")

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy=lazy),
                df_expected_row,
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        (
            "input_values",
            "input_type",
            "return_dtypes",
            "mapping",
            "library",
        ),
        [
            (
                ["01/02/2020", "20/03/1990"],
                "Datetime",
                {"a": "Categorical"},
                {"a": {"a": "aaa"}},
                "pandas",
            ),
        ],
    )
    def test_error_for_bad_types(
        self,
        library,
        from_json,
        lazy,
        input_values,
        input_type,
        return_dtypes,
        mapping,
    ):
        """Test expected error is raised for unexpected type."""

        df_dict = {"a": input_values}
        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)
        df = nw.from_native(df)
        if input_type == "Datetime":
            df = df.with_columns(nw.col("a").str.to_datetime(format="%d/%m/%Y"))
        schema = df.schema
        df = df.to_native()

        transformer = MapIntegerColumnsTransformer(
            mappings=mapping, return_dtypes=return_dtypes
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        bad_types = {"a": schema["a"]}
        msg = rf"{transformer.classname()}: transformer can only handle Int8/Int16/Int32/Int64/UInt8/UInt16/UInt32/UInt64 type columns but got columns with types {bad_types}"

        with pytest.raises(
            TypeError,
            match=re.escape(msg),
        ):
            transformer.transform(_convert_to_lazy(df, lazy=lazy))

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize(
        "library",
        ["pandas", "polars"],
    )
    @pytest.mark.parametrize(
        "from_json",
        [True, False],
    )
    def test_can_handle_lots_of_mappings(self, library, lazy, from_json):
        """older implementations had issues erroring for too many mappings, include
        this stress test
        """
        df_dict = {"a": range(1000)}

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        mappings = {"a": {i: i + 1 for i in range(1000)}}

        expected_df_dict = {"a": range(1, 1001)}

        expected_df = dataframe_init_dispatch(
            dataframe_dict=expected_df_dict, library=library
        )

        transformer = MapIntegerColumnsTransformer(
            mappings=mappings, return_dtypes={"a": "Int64"}
        )

        transformer = _handle_from_json(transformer, from_json)

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        output = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(_collect_frame(output, lazy=lazy), expected_df)


class TestOtherBaseBehaviour(
    OtherBaseBehaviourTests,
    EmptyMappingsFitTransformPassTests,
):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapIntegerColumnsTransformer"

    def test_json_round_trip_preserves_numeric_mapping_keys(self):
        """Test numeric mapping keys survive a real JSON round trip."""
        transformer = MapIntegerColumnsTransformer(
            mappings={"a": {-999: 0}},
            return_dtypes={"a": "Int64"},
        )

        serialized = json.loads(json.dumps(transformer.to_json()))
        restored = MapIntegerColumnsTransformer.from_json(serialized)

        assert restored.mappings == {"a": {-999: 0}}

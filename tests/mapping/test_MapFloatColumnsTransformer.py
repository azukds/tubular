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
from tubular.mapping import MapFloatColumnsTransformer


class TestInit(BaseMappingTransformerInitTests):
    """Tests for transformer.init()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapFloatColumnsTransformer"


class TestFit(GenericFitTests):
    """Tests for transformer.fit()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapFloatColumnsTransformer"


class TestTransform(BaseMappingTransformerTransformTests):
    """Tests for transformer.transform()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapFloatColumnsTransformer"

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
            # - value can't be mapped to None for int return
            # - none value mapped
            "a": {0.0: 0, 1.0: 1, None: 1, -1.0: -1, 10.0: 10, -50.0: 50},
            # int case
            # - values left unmapped
            # - none value still mapped as needed for cast
            "b": {None: 0, 0.0: 1},
            # float case
            # - value mapped to None
            # - none value unmapped
            "c": {1.0: None, 0.0: 1.0, -1.0: -10.0, 10.0: 1.0, -50.0: 100.0},
            # float case
            # - values left unmapped
            # - None mapped
            "d": {10.0: 0.0, None: 1.0},
            # string case
            # - value mapped to None
            # - none value unmapped
            "e": {-50.0: None, 1.0: "one", -1.0: "neg one", 10.0: "10", 0.0: "zero"},
            # string case
            # - values left unmapped
            # - None mapped
            "f": {-1: "neg 1", None: "None"},
            # categorical case
            # - value mapped to None
            # - none value unmapped
            "g": {-50.0: None, 1.0: "one", -1.0: "neg one", 10.0: "10", 0.0: "zero"},
            # categorical case
            # - leave values unmapped
            # - None mapped
            "h": {-1.0: "neg 1", None: "None"},
            # bool case
            # - value mapped to None
            # - none value unmapped
            "i": {1.0: True, -50.0: None, 0.0: False, -1.0: False, 10.0: True},
            # bool case, None mapped
            # - still have to map all values
            # - None mapped
            "j": {
                1.0: False,
                -50.0: False,
                0.0: True,
                -1.0: True,
                10.0: False,
                None: False,
            },
        }

        return_dtypes = {
            "a": "Int64",
            "b": "Int64",
            "c": "Float64",
            "d": "Float64",
            "e": "String",
            "f": "String",
            "g": "Categorical",
            "h": "Categorical",
            "i": "Boolean",
            "j": "Boolean",
        }

        values = [1.0, 0.0, -1.0, 10.0, -50.0, None]
        columns = return_dtypes.keys()
        input_dict = dict.fromkeys(columns, values)

        output_dict = {
            "a": [1, 0, -1, 10, 50, 1],
            "b": [1, 1, -1, 10, -50, 0],
            "c": [None, 1.0, -10.0, 1.0, 100.0, None],
            "d": [1.0, 0.0, -1.0, 0.0, -50.0, 1.0],
            "e": ["one", "zero", "neg one", "10", None, None],
            "f": ["1.0", "0.0", "neg 1", "10.0", "-50.0", "None"],
            "g": ["one", "zero", "neg one", "10", None, None],
            "h": ["1.0", "0.0", "neg 1", "10.0", "-50.0", "None"],
            "i": [True, False, False, True, None, None],
            "j": [False, True, True, False, False, False],
        }

        df = dataframe_init_dispatch(input_dict, library)

        to_bool = [col for col in return_dtypes if return_dtypes[col] == "Boolean"]
        to_cat = [col for col in return_dtypes if return_dtypes[col] == "Categorical"]

        if library == "pandas":
            for col in to_bool:
                df[col] = df[col].convert_dtypes(convert_integer=False)

        expected = dataframe_init_dispatch(
            dataframe_dict=output_dict,
            library=library,
        )

        expected = nw.from_native(expected)

        for col in to_cat:
            expected = expected.with_columns(nw.col(col).cast(nw.Categorical))

        expected = expected.to_native()

        if library == "pandas":
            for col in to_bool:
                expected[col] = expected[col].convert_dtypes()

        transformer = MapFloatColumnsTransformer(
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
        for i in range(len(df)):
            df_transformed_row = transformer.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy=lazy)
            )
            df_expected_row = expected[[i]].to_native()

            if library == "pandas":
                # pandas categorical type has info on values, so
                # update single row categorical types to forget unseen values
                for col in to_cat:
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

        transformer = MapFloatColumnsTransformer(
            mappings=mapping, return_dtypes=return_dtypes
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        bad_types = {"a": schema["a"]}
        msg = rf"{transformer.classname()}: transformer can only handle Float64/Float32 type columns but got columns with types {bad_types}"

        with pytest.raises(
            TypeError,
            match=re.escape(msg),
        ):
            transformer.transform(_convert_to_lazy(df, lazy=lazy))

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    def test_error_for_non_nullable_type_mapped_to_bool(
        self,
        from_json,
        lazy,
    ):
        """Test expected error is raised for unexpected type."""

        df_dict = {"a": [1.0, 2.0, 3.0]}
        df = dataframe_init_dispatch(dataframe_dict=df_dict, library="pandas")

        transformer = MapFloatColumnsTransformer(
            mappings={"a": {1.0: True, 2.0: False, 3.0: None}},
            return_dtypes={"a": "Boolean"},
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        dtype = {"a": df["a"].dtype}

        msg = rf"{transformer.classname()}: For pandas, casting to boolean from non-nullable dtypes is unsafe, please use df.convert_dtypes to convert types of bad cols {dtype}."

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
        df_dict = {"a": [float(i) for i in range(1000)]}

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        mappings = {"a": {float(i): i + 1 for i in range(1000)}}

        expected_df_dict = {"a": range(1, 1001)}

        expected_df = dataframe_init_dispatch(
            dataframe_dict=expected_df_dict, library=library
        )

        transformer = MapFloatColumnsTransformer(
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

    def test_json_round_trip_preserves_numeric_mapping_keys(self):
        """Test numeric mapping keys survive a real JSON round trip."""
        transformer = MapFloatColumnsTransformer(
            mappings={"a": {-999.0: 0}},
            return_dtypes={"a": "Int64"},
        )

        serialized = json.loads(json.dumps(transformer.to_json()))
        restored = MapFloatColumnsTransformer.from_json(serialized)

        assert restored.mappings == {"a": {-999: 0}}

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapFloatColumnsTransformer"

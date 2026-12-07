import re

import narwhals as nw
import pytest
from narwhals.exceptions import InvalidOperationError as NarwhalsInvalidOperationError
from polars.exceptions import InvalidOperationError as PolarsInvalidOperationError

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
from tubular.mapping import MapBooleanColumnsTransformer


class TestInit(BaseMappingTransformerInitTests):
    """Tests for transformer.init()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapBooleanColumnsTransformer"


class TestFit(GenericFitTests):
    """Tests for transformer.fit()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapBooleanColumnsTransformer"


class TestTransform(BaseMappingTransformerTransformTests):
    """Tests for transformer.transform()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MapBooleanColumnsTransformer"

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
            "a": {True: 1, False: 0, None: 1},
            # int case, values left unmapped
            "b": {None: 1},
            # float case
            "c": {True: 1.0, False: 0.0},
            # float case, None mapped
            "d": {True: 1.0, False: 0.0, None: 1.0},
            # float case, map value to None
            "e": {True: 1.0, False: None},
            # float case, values left unmapped
            "f": {True: 1.0},
            # string case, None mapped
            "g": {True: "True", False: "False", None: "None"},
            # string case
            "h": {True: "True", False: "False"},
            # string case, value mapped to None
            "i": {True: None, False: "False"},
            # categorical case, None mapped
            "j": {True: "True", False: "False", None: "None"},
            # categorical case
            "k": {True: "True", False: "False"},
            # categorical case, value mapped to None
            "l": {True: None, False: "False"},
            # bool case
            "m": {True: False, False: True},
            # bool case, None mapped
            "n": {True: False, False: True, None: False},
            # bool case, value mapped to None
            "o": {True: None, False: True},
            # bool case, values left unmapped
            "p": {True: False},
        }

        return_dtypes = {
            "a": "Int64",
            "b": "Int64",
            "c": "Float64",
            "d": "Float64",
            "e": "Float64",
            "f": "Float64",
            "g": "String",
            "h": "String",
            "i": "String",
            "j": "Categorical",
            "k": "Categorical",
            "l": "Categorical",
            "m": "Boolean",
            "n": "Boolean",
            "o": "Boolean",
            "p": "Boolean",
        }

        values = [True, False, None]
        columns = return_dtypes.keys()
        input_dict = dict.fromkeys(columns, values)

        output_dict = {
            "a": [1, 0, 1],
            "b": [1, 0, 1],
            "c": [1.0, 0.0, None],
            "d": [1.0, 0.0, 1.0],
            "e": [1.0, None, None],
            "f": [1.0, 0.0, None],
            "g": ["True", "False", "None"],
            "h": ["True", "False", None],
            "i": [None, "False", None],
            "j": ["True", "False", "None"],
            "k": ["True", "False", None],
            "l": [None, "False", None],
            "m": [False, True, None],
            "n": [False, True, False],
            "o": [None, True, None],
            "p": [False, False, None],
        }

        df = dataframe_init_dispatch(input_dict, library)

        # convert object to boolean type
        if library == "pandas":
            df = df.convert_dtypes()

        expected = dataframe_init_dispatch(
            dataframe_dict=output_dict,
            library=library,
        )

        # convert to pyarrow types,
        # as input was boolean pyarrow type
        if library == "pandas":
            int_cols = [col for col in return_dtypes if return_dtypes[col] == "Int64"]
            float_cols = [
                col for col in return_dtypes if return_dtypes[col] == "Float64"
            ]
            cat_cols = [
                col for col in return_dtypes if return_dtypes[col] == "Categorical"
            ]
            string_cols = [
                col for col in return_dtypes if return_dtypes[col] == "String"
            ]
            bool_cols = [
                col for col in return_dtypes if return_dtypes[col] == "Boolean"
            ]

            for col in int_cols:
                expected[col] = expected[col].astype("Int64")
            for col in float_cols:
                expected[col] = expected[col].astype("Float64")
            for col in string_cols + cat_cols:
                expected[col] = expected[col].astype("string")
            for col in bool_cols:
                expected[col] = expected[col].convert_dtypes()

        expected = nw.from_native(expected)

        for col, value in return_dtypes.items():
            if value == "Categorical":
                expected = expected.with_columns(nw.col(col).cast(nw.Categorical))

        expected = expected.to_native()

        transformer = MapBooleanColumnsTransformer(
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
                for col in cat_cols:
                    df_expected_row[col] = df_transformed_row[col].astype("category")

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy=lazy),
                df_expected_row,
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_partial_string_mapping_errors(
        self,
        from_json,
        lazy,
        library,
    ):
        """Test expected error is raised if partial string mapping is attempted.

        Partial string mapping of booleans was found to be problematic as different type
        behaviour is observed between pandas/polars, and is inconsistent in single row
        scoring.
        """

        df_dict = {"a": [True, False, None]}
        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)
        if library == "pandas":
            df = df.convert_dtypes()

        transformer = MapBooleanColumnsTransformer(
            mappings={"a": {True: "true"}}, return_dtypes={"a": "String"}
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        # this error is handled by narwhals, so do not match on error text
        # which we do not control
        with pytest.raises(
            NarwhalsInvalidOperationError if not lazy else PolarsInvalidOperationError,
        ):
            _collect_frame(transformer.transform(_convert_to_lazy(df, lazy=lazy)), lazy)

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        (
            "input_values",
            "input_type",
            "return_dtypes",
            "mapping",
            "library",
            "error_type",
        ),
        [
            (
                ["01/02/2020", "20/03/1990"],
                "Datetime",
                {"a": "Categorical"},
                {"a": {"a": "aaa"}},
                "pandas",
                "unsupported_type",
            ),
            (
                ["01/02/2020", "20/03/1990"],
                "Datetime",
                {"a": "Categorical"},
                {"a": {"a": "aaa"}},
                "polars",
                "unsupported_type",
            ),
            # test these just for pandas, should error for old non nullable bool types
            (
                [True, None],
                "Object",
                {"a": "Categorical"},
                {"a": {True: "aaa"}},
                "pandas",
                "unsupported_type",
            ),
            (
                [True, False],
                "bool",
                {"a": "Categorical"},
                {"a": {True: False}},
                "pandas",
                "non-nullable",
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
        error_type,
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

        transformer = MapBooleanColumnsTransformer(
            mappings=mapping, return_dtypes=return_dtypes
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=False):
            return

        transformer = _handle_from_json(transformer, from_json)

        if error_type == "non-nullable":
            bad_cols = {"a": df["a"].dtype}
            msg = f"{transformer.classname()}: For pandas, casting to boolean from non-nullable dtypes is unsafe, please use df.convert_dtypes to convert types of bad cols {bad_cols}."

        else:
            bad_types = {"a": schema["a"]}
            msg = rf"{transformer.classname()}: transformer can only handle Boolean type columns but got columns with types {bad_types}"

        with pytest.raises(
            TypeError,
            match=re.escape(msg),
        ):
            transformer.transform(_convert_to_lazy(df, lazy=lazy))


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
        cls.transformer_name = "MapBooleanColumnsTransformer"

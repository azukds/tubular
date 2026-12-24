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
            # - value can't be mapped to None for int return
            # - falsey value mapped to value
            # - none value mapped
            "a": {True: 0, False: 1, None: 1},
            # int case
            # - values left unmapped
            # - none value still mapped as needed for cast
            # - truthy value mapped to value
            "b": {None: 1, True: 1},
            # float case
            # - value mapped to None
            # - falsey value mapped to value
            # - none value unmapped
            "c": {True: None, False: 1.0},
            # float case
            # - values left unmapped
            # - truthy value mapped to value
            # - None mapped
            "d": {True: 0.0, None: 1.0},
            # string case
            # - value mapped to None
            # - none value unmapped
            "e": {True: None, False: "True"},
            # string case
            # - have to map all values
            # - None mapped
            "f": {True: "True", False: "False", None: "None"},
            # categorical case
            # - value mapped to None
            # - none value unmapped
            "g": {True: None, False: "True"},
            # categorical case
            # - have to map all values
            # - None mapped
            "h": {True: "True", False: "False", None: "None"},
            # bool case
            # - value mapped to None
            # - falsey value mapped to value
            # - none value unmapped
            "i": {True: None, False: True},
            # bool case, None mapped
            # - values left unmapped
            # - truthy value mapped to value
            # - None mapped
            "j": {True: False, None: False},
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

        values = [True, False, None]
        columns = return_dtypes.keys()
        input_dict = dict.fromkeys(columns, values)

        output_dict = {
            "a": [0, 1, 1],
            "b": [1, 0, 1],
            "c": [None, 1.0, None],
            "d": [0.0, 0.0, 1.0],
            "e": [None, "True", None],
            "f": ["True", "False", "None"],
            "g": [None, "True", None],
            "h": ["True", "False", "None"],
            "i": [None, True, None],
            "j": [False, False, False],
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


class TestSelect:
    """Tests for select pruning of per column attributes."""

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_select_prunes_per_column_args_from_json(self, library):
        """Dropped columns should not be retained in mappings/return_dtypes
        (including in json), and a reloaded transformer should match."""
        # pandas needs nullable boolean types
        df = nw.maybe_convert_dtypes(
            nw.from_native(
                dataframe_init_dispatch(
                    {"a": [True, False, True], "b": [False, False, True]},
                    library=library,
                )
            )
        ).to_native()
        transformer = MapBooleanColumnsTransformer(
            mappings={"a": {True: 1, False: 0}, "b": {True: 3, False: 2}},
            return_dtypes={"a": "Int8", "b": "Int8"},
        )
        expected = nw.from_native(transformer.transform(df)).select("a")

        transformer.select(["a"])

        assert transformer.columns == ["a"]
        assert transformer.mappings == {"a": {True: 1, False: 0}}
        assert transformer.return_dtypes == {"a": "Int8"}

        json_dict = transformer.to_json()
        assert set(json_dict["init"]["mappings"]) == {"a"}
        assert set(json_dict["init"]["return_dtypes"]) == {"a"}

        output = nw.from_native(transformer.transform(df))
        assert_frame_equal_dispatch(
            output.select("a").to_native(), expected.to_native()
        )
        # b was dropped, so is left as is, as booleans
        assert_frame_equal_dispatch(
            output.select("b").to_native(), nw.from_native(df).select("b").to_native()
        )

        reloaded = MapBooleanColumnsTransformer.from_json(json_dict)
        assert reloaded.columns == ["a"]
        assert_frame_equal_dispatch(reloaded.transform(df), output.to_native())

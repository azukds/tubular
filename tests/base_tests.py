# tests to apply to all columns str or list transformers
import copy
import inspect
import re

import joblib
import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
import sklearn.base as b
from beartype.roar import BeartypeCallHintParamViolation
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
)


class GenericInitTests:
    """
    Generic tests for transformer.init(). This test class does not contain tests for the behaviours
    associated with the "columns" argument because the structure of this argument varies between
    transformers. In this file are other test classes that inherit from this one which are specific
    to the different "columns" argument structures. Please choose the appropriate one of them to inherit
    when writing tests unless the transformer is a special case and needs unique tests written for
    "columns", in which case inherit this class.

    Note this class name deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    def test_print(self, initialized_transformers):
        """Test that transformer can be printed.
        If an error is raised in this test it will not prevent the transformer from working correctly,
        but will stop other unit tests passing.
        """

        print(initialized_transformers[self.transformer_name])

    def test_clone(self, initialized_transformers):
        """Test that transformer can be used in sklearn.base.clone function."""

        b.clone(initialized_transformers[self.transformer_name])

    @pytest.mark.parametrize("non_bool", [1, "True", {"a": 1}, [1, 2], None])
    def test_verbose_non_bool_error(
        self,
        non_bool,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if verbose is not specified as a bool."""

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                verbose=non_bool,
                **minimal_attribute_dict[self.transformer_name],
            )

    def test_unexpected_kwarg_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        with pytest.raises(
            TypeError,
            match=re.escape(
                "__init__() got an unexpected keyword argument 'unexpected_kwarg'",
            ),
        ):
            uninitialized_transformers[self.transformer_name](
                unexpected_kwarg=True,
                **minimal_attribute_dict[self.transformer_name],
            )

    def test_drop_original_warning(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test warning is raised if deprecated drop_original argument is passed."""

        with pytest.warns(
            UserWarning,
            match=f"{self.transformer_name}: drop_original argument has "
            "been deprecated and will have no effect",
        ):
            uninitialized_transformers[self.transformer_name](
                drop_original=True,
                **minimal_attribute_dict[self.transformer_name],
            )


class ColumnStrListInitTests(GenericInitTests):
    """
    Tests for BaseTransformer.init() behaviour specific to when a transformer takes columns as string or list.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "non_string",
        [1, True, {"a": 1}, [1, 2], None, np.inf, np.nan],
    )
    def test_columns_list_element_error(
        self,
        non_string,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if columns list contains non-string elements."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["columns"] = [non_string, non_string]

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](**args)

    @pytest.mark.parametrize(
        "non_string_or_list",
        [
            1,
            True,
            {"a": 1},
            None,
            np.inf,
            np.nan,
        ],
    )
    def test_columns_non_string_or_list_error(
        self,
        non_string_or_list,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if columns is not passed as a string or list."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["columns"] = non_string_or_list

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](**args)


class SeparatorInitMixintests:
    """
    Tests for BaseTransformer.init() behaviour specific to when a transformer accepts a "separator" column.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "separator",
        [1, True, {"a": 1}, [1, 2], None, np.inf, np.nan],
    )
    def test_separator_type_error(
        self,
        separator,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if any type other than str passed to separator"""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["separator"] = separator

        with pytest.raises(
            TypeError,
            match=re.escape(
                f"{self.transformer_name}: separator should be str",
            ),
        ):
            uninitialized_transformers[self.transformer_name](**args)


class WeightColumnInitMixinTests:
    """
    Tests for BaseTransformer.init() behaviour specific to when a transformer takes accepts a weight column.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize("weights_column", [0, ["a"], {"a": 10}])
    def test_weight_arg_errors(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        weights_column,
    ):
        """Test that appropriate errors are throw for bad weight arg."""
        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = weights_column

        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](**args)


class TwoColumnListInitTests(ColumnStrListInitTests):
    """
    Tests for BaseTransformer.init() behaviour specific to when a transformer takes two columns as a list.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize("non_list", ["a", "b", "c"])
    def test_columns_non_list_error(
        self,
        non_list,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if columns is passed as a string not a list."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["columns"] = non_list

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](**args)

    @pytest.mark.parametrize("list_length", [["a", "a", "a"], ["a"]])
    def test_list_length_error(
        self,
        list_length,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if list of any length other than 2 is passed"""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["columns"] = list_length

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](**args)


class GenericFitTests:
    """
    Generic tests for transformer.fit().
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_fit_returns_self(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        """Test fit returns self?."""

        df = minimal_dataframe_lookup[self.transformer_name]

        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy):
            return

        x_fitted = x.fit(
            _convert_to_lazy(df, lazy),
            df["a"],
        )

        assert x_fitted is x, (
            f"Returned value from {self.transformer_name}.fit not as expected."
        )

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_fit_not_changing_data(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        """Test fit does not change X."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy):
            return

        original_df = copy.deepcopy(df)

        x.fit(
            _convert_to_lazy(df, lazy),
            df["a"],
        )

        assert_frame_equal_dispatch(
            original_df,
            df,
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    @pytest.mark.parametrize("non_df", [1, True, "a", [1, 2], {"a": 1}, None])
    def test_X_non_df_error(
        self,
        initialized_transformers,
        non_df,
        minimal_dataframe_lookup,
    ):
        """Test an error is raised if X is not passed as a pd/pl.DataFrame."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not x.polars_compatible and isinstance(df, pl.DataFrame):
            return

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            x.fit(non_df, df["a"])

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    @pytest.mark.parametrize("non_series", [1, True, "a", [1, 2], {"a": 1}])
    def test_bad_type_error(
        self,
        non_series,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        """Test an error is raised if y is not passed as a pd/pl.Series."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if _check_if_skip_test(x, df, lazy):
            return

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            x.fit(
                _convert_to_lazy(df, lazy),
                y=non_series,
            )

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_blocked_for_from_json_transformer(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        "test that method is blocked once transformer has been through to/from json"

        transformer = initialized_transformers[self.transformer_name]

        df = minimal_dataframe_lookup[self.transformer_name]

        # skip polars test if not narwhalified
        if _check_if_skip_test(transformer, df, lazy):
            return

        # skip test if transformer not yet jsonable
        if not transformer.jsonable:
            return

        if transformer.FITS:
            transformer.fit(_convert_to_lazy(df, lazy), df["a"])

        transformer = transformer.from_json(transformer.to_json())

        with pytest.raises(
            RuntimeError,
            match=r"Transformers that are reconstructed from json only support .transform functionality, reinitialise a new transformer to use this method",
        ):
            transformer.fit(_convert_to_lazy(df, lazy), df["a"])


class EmptyColumnsFailTests:
    "Test that init errors if columns is empty."

    def test_init_is_unsuccessful(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        "Test transform can errors for empty columns."

        args = minimal_attribute_dict[self.transformer_name]
        args["columns"] = []

        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](**args)


class EmptyColumnsFitTransformPassTests:
    "test that fit/transform does not error if columns is empty."

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_empty_columns_is_successful(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        "Test fit and transform can run successfully for empty columns."

        df = minimal_dataframe_lookup[self.transformer_name]
        args = minimal_attribute_dict[self.transformer_name]
        args["columns"] = []
        x = uninitialized_transformers[self.transformer_name](**args)

        # skip polars test if not narwhalified
        if _check_if_skip_test(x, df, lazy):
            return

        x.fit(
            _convert_to_lazy(df, lazy),
            df["a"],
        )

        output = x.transform(_convert_to_lazy(df, lazy))

        assert_frame_equal_dispatch(df, _collect_frame(output, lazy))


class EmptyMappingsFitTransformPassTests:
    "test that fit/transform does not error if mappings is empty."

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_empty_mappings_is_successful(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        "Test fit and transform can run successfully for empty mappings."

        df = minimal_dataframe_lookup[self.transformer_name]
        args = minimal_attribute_dict[self.transformer_name]
        args["mappings"] = {}
        args["return_dtypes"] = {}
        x = uninitialized_transformers[self.transformer_name](**args)

        # skip polars test if not narwhalified
        if _check_if_skip_test(x, df, lazy):
            return

        x.fit(
            _convert_to_lazy(df, lazy),
            df["a"],
        )

        output = x.transform(_convert_to_lazy(df, lazy))

        assert_frame_equal_dispatch(df, _collect_frame(output, lazy))


class EmptyCappingsFitTransformPassTests:
    "test that fit/transform does not error if cappings dicts are empty."

    @pytest.mark.parametrize(
        "arg",
        ["capping_values", "quantiles"],
    )
    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_empty_cappings_is_successful(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
        lazy,
        arg,
    ):
        "Test fit and transform can run successfully for empty cappings dicts."

        df = minimal_dataframe_lookup[self.transformer_name]
        args = minimal_attribute_dict[self.transformer_name]
        args[arg] = {}
        other_arg = "quantiles" if arg == "capping_values" else "capping_values"
        args[other_arg] = None
        x = uninitialized_transformers[self.transformer_name](**args)

        # skip polars test if not narwhalified
        if _check_if_skip_test(x, df, lazy):
            return

        x.fit(
            _convert_to_lazy(df, lazy),
            df["a"],
        )

        output = x.transform(_convert_to_lazy(df, lazy))

        assert_frame_equal_dispatch(df, _collect_frame(output, lazy))


class CheckNumericFitMixinTests:
    """
    Tests for BaseTransformer.init() behaviour specific to when a transformer used.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    def test_exception_raised(self, initialized_transformers, minimal_dataframe_lookup):
        """Test an exception is raised if non numeric columns are passed in X."""
        df = minimal_dataframe_lookup[self.transformer_name]
        df["a"] = "string"

        x = initialized_transformers[self.transformer_name]

        with pytest.raises(
            TypeError,
            match=re.escape(
                f"{self.transformer_name}: The following columns are not numeric in X; ['a']",
            ),
        ):
            x.fit(df)


class WeightColumnFitMixinTests:
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_fit_returns_self_weighted(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
    ):
        """Test fit returns self?."""
        df = minimal_dataframe_lookup[self.transformer_name]

        uninitialized_transformer = uninitialized_transformers[self.transformer_name]
        # skip polars test if not narwhalified
        if not uninitialized_transformer.polars_compatible and isinstance(
            df,
            pl.DataFrame,
        ):
            return

        df = nw.from_native(df)
        native_backend = nw.get_native_namespace(df)

        args = minimal_attribute_dict[self.transformer_name].copy()
        # insert weight column
        weight_column = "weight_column"
        args["weights_column"] = weight_column
        df = df.with_columns(
            nw.new_series(
                weight_column,
                np.arange(1, len(df) + 1),
                backend=native_backend,
            ),
        )

        df = nw.to_native(df)

        transformer = uninitialized_transformer(**args)

        x_fitted = transformer.fit(df, df["a"])

        assert x_fitted is transformer, (
            f"Returned value from {self.transformer_name}.fit not as expected."
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_fit_not_changing_data_weighted(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
    ):
        """Test fit does not change X - when weights are used."""
        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not uninitialized_transformer.polars_compatible and isinstance(
            df,
            pl.DataFrame,
        ):
            return

        df = nw.from_native(df)
        native_backend = nw.get_native_namespace(df)
        # insert weight column
        weight_column = "weight_column"
        df = df.with_columns(
            nw.new_series(
                weight_column,
                np.arange(1, len(df) + 1),
                backend=native_backend,
            ),
        )

        original_df = df.clone()

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = weight_column

        transformer = uninitialized_transformer(**args)

        df = nw.to_native(df)
        original_df = nw.to_native(original_df)

        transformer.fit(df, df["a"])

        assert_frame_equal_dispatch(df, original_df)

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    @pytest.mark.parametrize("bad_weight_value", [np.nan, None, np.inf, -np.inf, -1, 0])
    def test_bad_values_in_weights_are_handled_successfully(
        self,
        bad_weight_value,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
    ):
        """Test that fit is able to filter out bad weight values and still run"""

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not uninitialized_transformer.polars_compatible and isinstance(
            df,
            pl.DataFrame,
        ):
            return

        df = nw.from_native(df)
        native_backend = nw.get_native_namespace(df)

        args = minimal_attribute_dict[self.transformer_name].copy()
        weight_column = "weight_column"
        args["weights_column"] = weight_column

        df = df.with_columns(
            nw.new_series(
                weight_column,
                [*[bad_weight_value], *np.arange(2, len(df) + 1)],
                backend=native_backend,
            ),
        )

        df = nw.to_native(df)

        transformer = uninitialized_transformer(**args)

        transformer.fit(df, df["a"])

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_weight_col_non_numeric(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
    ):
        """Test an error is raised if weight is not numeric."""

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not uninitialized_transformer.polars_compatible and isinstance(
            df,
            pl.DataFrame,
        ):
            return

        df = nw.from_native(df)

        weight_column = "weight_column"
        error = r"weight column must be numeric."
        df = df.with_columns(nw.lit("a").alias(weight_column))
        df = nw.to_native(df)

        # using check_weights_column method to test correct error is raised for transformers that use weights

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = weight_column

        transformer = uninitialized_transformer(**args)

        with pytest.raises(
            ValueError,
            match=error,
        ):
            transformer.fit(df, df["a"])

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_weight_not_in_X_error(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
    ):
        """Test an error is raised if weight is not in X"""

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not uninitialized_transformer.polars_compatible and isinstance(
            df,
            pl.DataFrame,
        ):
            return

        weight_column = "weight_column"
        error = rf"weight col \({weight_column}\) is not present in columns of data"

        # using check_weights_column method to test correct error is raised for transformers that use weights

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = weight_column

        transformer = uninitialized_transformer(**args)

        with pytest.raises(
            ValueError,
            match=error,
        ):
            transformer.fit(df, df["a"])


class DummyWeightColumnMixinTests:
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_errors_raised_if_unit_weights_column_exists_but_bad_type(
        self,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
        uninitialized_transformers,
    ):
        """Test that error is raised if 'unit_weights_column' already
        exists in data, but is non-numeric"""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = None

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        transformer = uninitialized_transformer(**args)

        df_dict = {}

        bad_weight_values = ["a"] * len(df)

        df_dict["unit_weights_column"] = bad_weight_values

        df = nw.from_native(df)
        backend = nw.get_native_namespace(df)
        new_cols = [
            nw.new_series(name=name, values=df_dict[name], backend=backend).alias(name)
            for name in df_dict
        ]
        df = df.with_columns(
            new_cols,
        )
        df = df.to_native()

        unit_weights_column = "unit_weights_column"

        msg = f"{unit_weights_column} is present in X and non-numeric, transformer logic requires this to be an all 1 value column."
        with pytest.raises(
            TypeError,
            match=msg,
        ):
            transformer.fit(df, df["a"])

    @pytest.mark.parametrize("verbose", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_warns_if_unit_weights_column_reused(
        self,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
        uninitialized_transformers,
        verbose,
        recwarn,
    ):
        """Test that a warning is raised is unit_weight_column is reused (if verbose)"""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = None
        args["verbose"] = verbose

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        transformer = uninitialized_transformer(**args)

        df_dict = {}

        weight_values = [1] * len(df)

        df_dict["unit_weights_column"] = weight_values

        df = nw.from_native(df)
        backend = nw.get_native_namespace(df)
        new_cols = [
            nw.new_series(name=name, values=df_dict[name], backend=backend).alias(name)
            for name in df_dict
        ]
        df = df.with_columns(
            new_cols,
        )
        df = df.to_native()

        transformer.fit(df, df["a"])

        unit_weights_column = "unit_weights_column"
        msg = f"column {unit_weights_column} is present in X, transformer logic will assume this column contains all 1 values."

        if not verbose:
            assert ~any(msg in str(w.message) for w in recwarn), (
                "unexpected warning raised from _create_unit_weights_column"
            )

        else:
            assert any(msg in str(w.message) for w in recwarn), (
                "expected warning not raised from _create_unit_weights_column"
            )


class FailedFitWeightFilterTest:
    """Test that expected error is thrown during fit if all rows are filtered for invalid weights."""

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_failed_fit_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
    ):
        """Test error is thrown if all rows are filtered during fit"""

        args = minimal_attribute_dict[self.transformer_name].copy()
        weight_column = "weight_column"
        args["weights_column"] = weight_column

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        df = nw.from_native(df)
        df = df.with_columns(nw.lit(0).alias("weight_column"))
        df = nw.to_native(df)

        transformer = uninitialized_transformer(**args)

        msg = "fit has failed for columns .*, it is possible that all rows are invalid - check for null/negative weights, all null columns, or other invalid conditions listed in the docstring"

        with pytest.raises(ValueError, match=msg):
            transformer.fit(df, df["a"])


class GenericTransformTests:
    """
    Generic tests for transformer.transform().
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    @pytest.mark.parametrize("non_df", [1, True, "a", [1, 2], {"a": 1}, None])
    def test_non_pd_or_pl_type_error(
        self,
        non_df,
        initialized_transformers,
        minimal_dataframe_lookup,
        from_json,
    ):
        """Test that an error is raised in transform is X is not a pd/pl.DataFrame."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False, from_json=from_json):
            return

        x = x.fit(df, df["a"])

        x = _handle_from_json(x, from_json)

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            x.transform(X=non_df)

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_original_df_not_updated(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
        from_json,
    ):
        """Test that the original dataframe is not transformed when transform method used
        and copy attr True"""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]
        x.copy = True

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        original_df = copy.deepcopy(df)

        x = x.fit(df, df["a"])

        x = _handle_from_json(x, from_json)

        _ = x.transform(
            _convert_to_lazy(df, lazy),
        )

        assert_frame_equal_dispatch(df, original_df)

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_get_transform_exprs_returns_list_of_exprs(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        from_json,
    ):
        """Test that get_transform_exprs returns a list of narwhals expressions,
        so that exprs from several transformers can be combined with
        df.with_columns(*exprs)."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        get_transform_exprs = getattr(x, "get_transform_exprs", None)

        # skip transformers without a stateless get_transform_exprs method
        if get_transform_exprs is None or any(
            param.default is inspect.Parameter.empty
            for param in inspect.signature(get_transform_exprs).parameters.values()
        ):
            return

        if _check_if_skip_test(x, df, lazy=False, from_json=from_json):
            return

        x = x.fit(df, df["a"])

        x = _handle_from_json(x, from_json)

        transform_exprs = x.get_transform_exprs()

        assert isinstance(transform_exprs, list), (
            f"expected get_transform_exprs to return a list, got {type(transform_exprs)}"
        )
        assert all(isinstance(expr, nw.Expr) for expr in transform_exprs)

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas"],
        indirect=True,
    )
    def test_pandas_index_not_updated(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        from_json,
    ):
        """Test that the original (pandas) dataframe index is not transformed when transform method used."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False, from_json=from_json):
            return

        # update to abnormal index
        df.index = [2 * i for i in df.index]

        original_df = copy.deepcopy(df)

        x = x.fit(df, df["a"])

        x = _handle_from_json(x, from_json)

        _ = x.transform(df)

        assert all(
            df.index == original_df.index,
        ), "pandas index has been altered by transform"

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_empty_in_empty_out(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
        from_json,
    ):
        """Test transforming empty frame returns empty frame"""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        x = x.fit(df, df["a"])

        df = nw.from_native(df)
        # take 0 rows from df
        df = df.head(0).to_native()

        x = _handle_from_json(x, from_json)

        output = x.transform(
            _convert_to_lazy(df, lazy),
        )

        output = nw.from_native(output)

        assert _collect_frame(output, lazy).shape[0] == 0, (
            "expected empty frame transform to return empty frame"
        )


class ReturnNativeTests:
    """
    Class to test that transform method can return either narwhals or native types.
    Writing this as mixin test until all transformers have been converted
    """

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_return_native_true(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
    ):
        """test native dataframe returned when return_native=True"""

        df = minimal_dataframe_lookup[self.transformer_name]
        args = minimal_attribute_dict[self.transformer_name]
        args["return_native"] = True
        x = uninitialized_transformers[self.transformer_name](**args)

        x.fit(df, df["a"])

        native_namespace = nw.get_native_namespace(df).__name__

        output = x.transform(df)

        if native_namespace == "pandas":
            assert isinstance(
                output,
                pd.DataFrame,
            ), "transformer should return native type when return_native=True"

        if native_namespace == "polars":
            assert isinstance(
                output,
                pl.DataFrame,
            ), "transformer should return native type when return_native=True"

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_return_native_false(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        minimal_dataframe_lookup,
    ):
        """test narwhals dataframe returned when return_native=False"""

        df = minimal_dataframe_lookup[self.transformer_name]
        args = minimal_attribute_dict[self.transformer_name]
        args["return_native"] = False
        x = uninitialized_transformers[self.transformer_name](**args)

        x.fit(df, df["a"])

        output = x.transform(df)

        assert isinstance(
            output,
            nw.DataFrame,
        ), "transformer should return narwhals type when return_native=True"

        # double check that both settings are equivalent
        x.return_native = True

        output2 = x.transform(df)

        assert_frame_equal_dispatch(output2, output.to_native())


class ColumnsCheckTests:
    """
    Tests for columns_check method.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "lazy",
        [True, False],
    )
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_columns_not_in_X_error(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
        lazy,
    ):
        """Test an error is raised if self.columns contains a value not in X."""
        df = nw.from_native(minimal_dataframe_lookup[self.transformer_name])

        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=lazy, from_json=False):
            return

        missing_col = "z"
        x.columns = ["a", missing_col]

        msg = f"variables {set(missing_col)} not in X"
        with pytest.raises(ValueError, match=msg):
            x.columns_check(X=_convert_to_lazy(df, lazy))


class CombineXYTests:
    """
    Tests for the BaseTransformer._combine_X_y method.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize("non_df", [1, True, "a", [1, 2], {"a": 1}, None])
    def test_X_not_DataFrame_error(
        self,
        non_df,
        initialized_transformers,
    ):
        """Test an exception is raised if X is not a DataFrame."""

        x = initialized_transformers[self.transformer_name]

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            x._combine_X_y(X=non_df, y=pd.Series([1, 2]))

    @pytest.mark.parametrize("non_series", [1, True, "a", [1, 2], {"a": 1}])
    def test_y_not_Series_error(
        self,
        non_series,
        initialized_transformers,
    ):
        """Test an exception is raised if y is not a Series."""

        x = initialized_transformers[self.transformer_name]

        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            x._combine_X_y(X=pd.DataFrame({"a": [1, 2]}), y=non_series)

    def test_output_same_indexes(
        self,
        initialized_transformers,
    ):
        """Test output is correct if X and y have the same index."""
        x = initialized_transformers[self.transformer_name]

        result = x._combine_X_y(
            X=pd.DataFrame({"a": [1, 2]}, index=[1, 2]),
            y=pd.Series([2, 4], index=[1, 2]),
        )

        expected_output = pd.DataFrame(
            {"a": [1, 2], "_temporary_response": [2, 4]},
            index=[1, 2],
        )

        pd.testing.assert_frame_equal(result, expected_output)

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_blocked_for_from_json_transformer(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
    ):
        "test that method is blocked once transformer has been through to/from json"

        transformer = initialized_transformers[self.transformer_name]

        df = minimal_dataframe_lookup[self.transformer_name]

        # skip test if transformer not yet jsonable
        if not transformer.jsonable:
            return

        if transformer.FITS:
            transformer.fit(df, df["a"])

        transformer = transformer.from_json(transformer.to_json())

        with pytest.raises(
            RuntimeError,
            match=r"Transformers that are reconstructed from json only support .transform functionality, reinitialise a new transformer to use this method",
        ):
            transformer._combine_X_y(df, df["a"])


class ToFromJsonTests:
    """
    Tests for the BaseTransformer.to_json and from_json methods

    These methods are mainly tested by the integratation of to/from json into our
    transform tests, so specific tests are limited.
    """

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_to_json_blocked_for_from_json_transformer(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
    ):
        "test that method is blocked once transformer has been through to/from json"

        transformer = initialized_transformers[self.transformer_name]

        df = minimal_dataframe_lookup[self.transformer_name]

        # skip test if transformer not yet jsonable
        if not transformer.jsonable:
            return

        if transformer.FITS:
            transformer.fit(df, df["a"])

        transformer = transformer.from_json(transformer.to_json())

        with pytest.raises(
            RuntimeError,
            match=r"Transformers that are reconstructed from json only support .transform functionality, reinitialise a new transformer to use this method",
        ):
            transformer.to_json()

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_to_json_blocked_for_non_jsonable_transformer(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
    ):
        "test that method is blocked if transformer is not yet jsonable"

        transformer = initialized_transformers[self.transformer_name]

        df = minimal_dataframe_lookup[self.transformer_name]

        # skip polars test if not narwhalified
        if not transformer.polars_compatible and isinstance(df, pl.DataFrame):
            return

        # skip test if transformer is jsonable
        if transformer.jsonable:
            return

        if transformer.FITS:
            transformer.fit(df, df["a"])

        with pytest.raises(
            RuntimeError,
            match=r"This transformer has not yet had to/from json functionality developed",
        ):
            transformer.to_json()

    def test_from_json_blocked_for_non_jsonable_transformer(
        self,
        initialized_transformers,
    ):
        "test that method is blocked is transformer not yet jsonable"

        transformer = initialized_transformers[self.transformer_name]

        # skip test if transformer is jsonable
        if transformer.jsonable:
            return

        with pytest.raises(
            RuntimeError,
            match=r"This transformer has not yet had to/from json functionality developed",
        ):
            transformer.from_json({})


class GetFeatureNamesOutTests:
    """
    Tests for the BaseTransformer.get_feature_names_out method.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_get_feature_names_out_matches_new_features(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """Test that the expected newly created features (if any) are indeed contained
        in the output df"""

        df = minimal_dataframe_lookup[self.transformer_name]

        x = initialized_transformers[self.transformer_name]

        # skip polars test if not narwhalified
        if not x.polars_compatible and isinstance(df, pl.DataFrame):
            return

        if x.FITS:
            x.fit(df, df["a"])
        output = x.transform(df)

        output_columns = set(output.columns)

        expected_new_columns = set(x.get_feature_names_out())

        # are expected columns in the data
        assert expected_new_columns.intersection(output_columns), (
            f"{x.classname()}: get_feature_names_out does not agree with output of .transform, expected {expected_new_columns} but got {output_columns}"
        )


class _SelectApplicableMixin:
    """Lets test classes for abstract/base transformers (which cannot be
    fitted/transformed directly) opt out of lineage/select tests, by setting
    select_tests_applicable = False.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_select_not_applicable(self):
        if not getattr(self, "select_tests_applicable", True):
            pytest.skip(
                f"{self.transformer_name}: lineage/select tests not applicable",
            )


class GetFeaturesOutLineageTests(_SelectApplicableMixin):
    """
    Tests for the BaseTransformer.get_features_out_lineage method.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_lineage_keys_match_feature_names_out(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """Lineage keys should be exactly the features the transformer outputs,
        and values should be lists of columns present in the input data."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False):
            return

        if x.FITS:
            x.fit(df, df["c"])

        lineage = x.get_features_out_lineage()

        assert set(lineage) == set(x.get_feature_names_out()), (
            f"{x.classname()}: lineage keys {set(lineage)} do not match "
            f"get_feature_names_out {set(x.get_feature_names_out())}"
        )

        for output, inputs in lineage.items():
            assert isinstance(inputs, list), (
                f"{x.classname()}: lineage for {output} should be a list, got {type(inputs)}"
            )
            missing = set(inputs).difference(df.columns)
            assert not missing, (
                f"{x.classname()}: lineage for {output} references columns {missing} not in input data"
            )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_lineage_is_independent_of_transformer(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """Mutating the returned lineage should not change the transformer, and
        each output should have its own list of inputs."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False):
            return

        if x.FITS:
            x.fit(df, df["c"])

        columns_before = list(x.columns)
        lineage_before = {
            output: list(inputs)
            for output, inputs in x.get_features_out_lineage().items()
        }

        lineage = x.get_features_out_lineage()

        # check that there are n different list mem allocations for
        # n different lineage keys
        assert len({id(inputs) for inputs in lineage.values()}) == len(lineage), (
            f"{x.classname()}: lineage outputs share the same list of inputs"
        )

        for inputs in lineage.values():
            inputs.append("mutated")
        lineage.clear()

        assert x.columns == columns_before, (
            f"{x.classname()}: mutating lineage changed columns to {x.columns}"
        )
        assert x.get_features_out_lineage() == lineage_before, (
            f"{x.classname()}: mutating lineage changed later lineage"
        )


class SelectTests(_SelectApplicableMixin):
    """
    Tests for the BaseTransformer.select method.

    select is only supported on fitted transformers (where fitting applies).
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @staticmethod
    def _fitted_transformer(transformer_name, initialized_transformers, lookup):
        """Return a (fitted if needed) transformer, or None if not testable with pandas."""
        x = initialized_transformers[transformer_name]
        df = lookup[transformer_name]
        if x.FITS:
            x.fit(df, df["c"])
        return x

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_select_returns_self(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        x = self._fitted_transformer(
            self.transformer_name, initialized_transformers, minimal_dataframe_lookup
        )

        assert x.select(x.get_feature_names_out()) is x, (
            f"{x.classname()}: select should return self"
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_select_all_features_is_noop(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        x = self._fitted_transformer(
            self.transformer_name, initialized_transformers, minimal_dataframe_lookup
        )
        expected = list(x.get_feature_names_out())

        x.select(expected)

        assert list(x.get_feature_names_out()) == expected, (
            f"{x.classname()}: selecting all features changed get_feature_names_out"
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_select_single_feature_restricts_outputs(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        x = self._fitted_transformer(
            self.transformer_name, initialized_transformers, minimal_dataframe_lookup
        )

        for feature in list(x.get_feature_names_out()):
            selected = copy.deepcopy(x).select([feature])

            assert list(selected.get_feature_names_out()) == [feature], (
                f"{x.classname()}: select([{feature!r}]) gave "
                f"{selected.get_feature_names_out()}"
            )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_selected_transform_matches_full_transform(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """For each output feature, the selected transformer should produce the
        same values for that feature as the full transformer."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False):
            return

        full = copy.deepcopy(x)
        full.fit(df, df["c"])
        full_output = nw.from_native(full.transform(df))

        for feature in list(full.get_feature_names_out()):
            selected = copy.deepcopy(full).select([feature])

            selected_output = nw.from_native(selected.transform(df))

            assert feature in selected_output.columns, (
                f"{x.classname()}: {feature} missing from output after select"
            )

            assert_frame_equal_dispatch(
                full_output.select(feature).to_native(),
                selected_output.select(feature).to_native(),
            )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_select_multiple_and_repeated_features_gives_no_duplicates(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """Selecting several features from one column, or repeating features,
        should not duplicate columns, and transform should match the full
        transformer."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False):
            return

        full = copy.deepcopy(x)
        full.fit(df, df["c"])
        full_output = nw.from_native(full.transform(df))
        features = list(full.get_feature_names_out())

        selected = copy.deepcopy(full).select([*features, *reversed(features)])

        assert len(selected.columns) == len(set(selected.columns)), (
            f"{x.classname()}: select produced duplicate columns {selected.columns}"
        )
        assert list(selected.get_feature_names_out()) == features, (
            f"{x.classname()}: select of all features changed outputs"
        )

        assert_frame_equal_dispatch(
            full_output.to_native(),
            nw.from_native(selected.transform(df)).to_native(),
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_select_nothing_gives_no_features(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        """Selecting no features should leave a transformer which creates none,
        without errors from get_feature_names_out or get_features_out_lineage."""
        x = self._fitted_transformer(
            self.transformer_name, initialized_transformers, minimal_dataframe_lookup
        )

        x.select([])

        assert list(x.get_feature_names_out()) == [], (
            f"{x.classname()}: select([]) left features {x.get_feature_names_out()}"
        )
        assert x.get_features_out_lineage() == {}, (
            f"{x.classname()}: select([]) left lineage {x.get_features_out_lineage()}"
        )

    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_select_nothing_then_transform_does_nothing(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
        from_json,
    ):
        """After selecting no features, the transformer (including once
        reconstructed from json) should still transform without error, and
        leave the data unchanged."""

        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False, from_json=from_json):
            return

        if x.FITS:
            x.fit(df, df["c"])

        x.select([])

        x = _handle_from_json(x, from_json=from_json)

        assert_frame_equal_dispatch(df, x.transform(df))

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup", ["pandas"], indirect=["minimal_dataframe_lookup"]
    )
    def test_select_unfitted_raises_not_fitted_error(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        """If transform needs the transformer to be fitted, then so does select,
        and it should raise a clear NotFittedError (not e.g. an AttributeError)."""
        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        # quick check if transformer needs to fit
        # the FITS attr is not reliable due to e.g.
        # CappingTransformer having fitting and non-fitting
        # paths
        try:
            x.transform(df)
        except NotFittedError:
            pass
        else:
            # transform works unfitted, so select should too
            x.select([])
            return

        with pytest.raises(NotFittedError):
            x.select([])

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["minimal_dataframe_lookup"],
    )
    def test_select_then_json_round_trip_matches(
        self,
        minimal_dataframe_lookup,
        initialized_transformers,
    ):
        """A transformer reconstructed from json after select should transform
        in the same way as the selected transformer."""
        df = minimal_dataframe_lookup[self.transformer_name]
        x = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(x, df, lazy=False, from_json=True):
            pytest.skip(f"{self.transformer_name}: json not applicable")

        if x.FITS:
            x.fit(df, df["c"])

        # first feature only
        x.select(list(x.get_feature_names_out())[:1])

        expected = x.transform(df)
        reloaded = x.from_json(x.to_json())

        assert reloaded.columns == x.columns
        assert list(reloaded.get_feature_names_out()) == list(x.get_feature_names_out())
        assert_frame_equal_dispatch(reloaded.transform(df), expected)

    @pytest.mark.parametrize(
        "two_column_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["two_column_dataframe_lookup"],
    )
    def test_select_reordered_features_gives_same_transformer(
        self,
        two_column_attribute_dict,
        two_column_dataframe_lookup,
        uninitialized_transformers,
    ):
        """The order features are requested in should not change the transformer."""
        if self.transformer_name not in two_column_attribute_dict:
            pytest.skip(f"{self.transformer_name}: no two column config")

        x = uninitialized_transformers[self.transformer_name](
            **two_column_attribute_dict[self.transformer_name]
        )
        df = two_column_dataframe_lookup[self.transformer_name]
        if x.FITS:
            x.fit(df, df["c"])

        features = list(x.get_feature_names_out())
        columns = list(x.columns)
        expected = x.transform(df)

        x.select(list(reversed(features)))

        assert list(x.columns) == columns
        assert list(x.get_feature_names_out()) == features
        assert_frame_equal_dispatch(x.transform(df), expected)

    @pytest.mark.parametrize(
        "two_column_dataframe_lookup",
        ["pandas", "polars"],
        indirect=["two_column_dataframe_lookup"],
    )
    def test_two_column_select_then_json_round_trip_matches(
        self,
        two_column_attribute_dict,
        two_column_dataframe_lookup,
        uninitialized_transformers,
    ):
        """After selecting one feature of a two column transformer, a transformer
        rebuilt from json should behave the same."""
        if self.transformer_name not in two_column_attribute_dict:
            pytest.skip(f"{self.transformer_name}: no two column config")

        x = uninitialized_transformers[self.transformer_name](
            **two_column_attribute_dict[self.transformer_name]
        )
        df = two_column_dataframe_lookup[self.transformer_name]
        if x.FITS:
            x.fit(df, df["c"])

        if _check_if_skip_test(x, df, lazy=False, from_json=True):
            pytest.skip(f"{self.transformer_name}: json not applicable")

        x.select(list(x.get_feature_names_out())[:1])

        expected = x.transform(df)
        reloaded = x.from_json(x.to_json())

        assert reloaded.columns == x.columns
        assert list(reloaded.get_feature_names_out()) == list(x.get_feature_names_out())
        assert_frame_equal_dispatch(reloaded.transform(df), expected)


class OtherBaseBehaviourTests(
    ColumnsCheckTests,
    CombineXYTests,
    GetFeatureNamesOutTests,
    GetFeaturesOutLineageTests,
    SelectTests,
    ToFromJsonTests,
):
    """
    Class to collect and hold tests for BaseTransformerBehaviour outside the three standard methods.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    def test_is_serialisable(self, initialized_transformers, tmp_path):
        path = tmp_path / "transformer.pkl"

        # serialise without raising error
        joblib.dump(initialized_transformers[self.transformer_name], path)

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_pipeline_raises_not_fitted_error_when_unfitted(
        self, initialized_transformers, minimal_dataframe_lookup
    ):
        """Test that a sklearn Pipeline with tubular transformers works when fitted, but raises NotFittedError when is_fitted_ is deleted."""
        transformer = initialized_transformers[self.transformer_name]
        df = minimal_dataframe_lookup[self.transformer_name]

        if _check_if_skip_test(transformer, df, lazy=False, from_json=False):
            return

        pipeline = Pipeline([("base_transformer", transformer)])

        # Fit the pipeline
        pipeline.fit(df, y=df["c"])

        # Transform should work
        result = pipeline.transform(df)
        assert result is not None

        # Delete is_fitted_ from the transformer
        del transformer.is_fitted_

        # Now transform should raise NotFittedError
        with pytest.raises(NotFittedError):
            pipeline.transform(df)

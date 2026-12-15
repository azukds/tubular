"""Shared tests for the capping transformers.

The mixins here are combined in the test files of each of the concrete
transformers (ValueCappingTransformer, QuantileCappingTransformer,
ValueOutOfRangeNullTransformer, QuantileOutOfRangeNullTransformer).

Tests are grouped along three axes;
- common
- Value vs Quantile
- Capping Vs OutOfRangeNull

Test classes using them should set the following in setup_class;
- transformer_name
- cap_arg: "capping_values" or "quantiles"

Note these deliberately avoid starting with "Test" so that the tests are not
run on import.
"""

import re

import narwhals as nw
import numpy as np
import polars as pl
import pytest
from beartype.roar import BeartypeCallHintParamViolation

import tests.test_data as d
from tests.base_tests import (
    DummyWeightColumnMixinTests,
    GenericFitTests,
    GenericInitTests,
    WeightColumnFitMixinTests,
    WeightColumnInitMixinTests,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
    dataframe_init_dispatch,
)
from tubular.capping import QuantileCappingTransformer

# valid capping info for each type of transformer, used where the specific
# values are not important to the test
VALID_CAPPING_INFO = {
    "capping_values": {"a": [2, 5], "b": [-1, 8]},
    "quantiles": {"a": [0.1, 0.9], "b": [0.2, 0.8]},
}


def build_transformer_with_capping_values(
    transformer_name,
    cap_arg,
    capping_values,
    minimal_attribute_dict,
    uninitialized_transformers,
):
    """Build a transformer ready to apply the given capping values in transform."""
    args = minimal_attribute_dict[transformer_name].copy()

    if cap_arg == "capping_values":
        args["capping_values"] = capping_values
        return uninitialized_transformers[transformer_name](**args)

    # placeholder quantiles, with None wherever there are no capping value
    args["quantiles"] = {
        col: [
            None if lower is None else 0.1,
            None if upper is None else 0.9,
        ]
        for col, (lower, upper) in capping_values.items()
    }

    transformer = uninitialized_transformers[transformer_name](**args)
    transformer.quantile_capping_values = capping_values
    transformer.is_fitted_ = True

    return transformer


class ClipOutputMixin:
    """Expected outputs for transformers which cap values at the capping range."""

    def expected_df_1(self, library="pandas"):
        """Expected output from test_expected_output_min_and_max_combinations."""
        df_dict = {
            "a": [2, 2, 3, 4, 5, 5, None],
            "b": [1, 2, 3, None, 7, 7, 7],
            "c": [None, 1, 2, 3, 0, 0, 0],
        }

        return dataframe_init_dispatch(dataframe_dict=df_dict, library=library)


class NullOutputMixin:
    """Expected outputs for transformers which null values outside the capping range."""

    def expected_df_1(self, library="pandas"):
        """Expected output from test_expected_output_min_and_max_combinations."""
        df_dict = {
            "a": [None, 2, 3, 4, 5, None, None],
            "b": [1, 2, 3, None, 7, None, None],
            "c": [None, 1, 2, 3, None, None, None],
        }

        return dataframe_init_dispatch(dataframe_dict=df_dict, library=library)


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


class GenericCappingInitTests(GenericInitTests):
    """Init tests for all capping transformers."""

    @pytest.mark.parametrize("non_string", [1, True])
    def test_columns_non_string_or_list_error(
        self,
        non_string,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test an error is raised if columns list contains non-string elements - note columns is
        derived from keys of the capping info."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = {non_string: {1: 2, 3: 4}}

        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](**args)

    @pytest.mark.parametrize(
        "bad_capping_info",
        [
            [],  # not a dict
            {"b": (None, 1)},  # non list item
            {"b": [None]},  # non length 2 list item
            {"b": [None, "a"]},  # non numeric
        ],
    )
    def test_capping_info_type_errors(
        self,
        bad_capping_info,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that an exception is raised if capping info is not a dict of length 2 lists of numerics/Nones."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = bad_capping_info

        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](**args)

    def test_lower_value_gte_upper_value_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that an exception is raised if for capping info dict[0] >= dict[1]."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = {"b": [0.8, 0.1]}

        with pytest.raises(
            ValueError,
            match=f"{self.transformer_name}: lower value is greater than or equal to upper value for key b",
        ):
            uninitialized_transformers[self.transformer_name](**args)

    def test_both_values_none_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that an exception is raised if both values for a column are None."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = {"b": [None, None]}

        with pytest.raises(
            ValueError,
            match=f"{self.transformer_name}: both values are None for key b",
        ):
            uninitialized_transformers[self.transformer_name](**args)

    @pytest.mark.parametrize("value", [(np.nan), (np.inf), (-np.inf)])
    def test_capping_value_nan_inf_error(
        self,
        value,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that an exception is raised if capping info contains np.nan or np.inf values."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = {"b": [0.8, value]}

        with pytest.raises(
            ValueError,
            match=f"{self.transformer_name}: item in {self.cap_arg} lists contains numpy NaN or Inf values",
        ):
            uninitialized_transformers[self.transformer_name](**args)

    def test_columns_derived_from_capping_info(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that columns attribute is the keys of the capping info."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = VALID_CAPPING_INFO[self.cap_arg]

        transformer = uninitialized_transformers[self.transformer_name](**args)

        assert transformer.columns == ["a", "b"], (
            "columns attribute not derived from capping info keys"
        )


class ValueCappingInitTests:
    """Init tests specific to capping transformers with user supplied values."""

    def test_capping_values_stored(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that capping_values arg is saved to attribute."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["capping_values"] = {"a": [2, 5], "b": [None, 7]}

        transformer = uninitialized_transformers[self.transformer_name](**args)

        assert transformer.capping_values == {"a": [2, 5], "b": [None, 7]}, (
            "capping_values attribute not set"
        )


class QuantileCappingInitTests(WeightColumnInitMixinTests):
    """Init tests specific to capping transformers which learn values from quantiles."""

    @pytest.mark.parametrize("out_range_value", [(-2), (1.2)])
    def test_quantiles_outside_range_error(
        self,
        out_range_value,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that an exception is raised if quantiles contain values outside [0, 1] range."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["quantiles"] = {"e": [0.1, 0.9], "f": [out_range_value, None]}

        with pytest.raises(
            ValueError,
            match=rf"{self.transformer_name}: quantile values must be in the range \[0, 1\] but got {out_range_value} for key f",
        ):
            uninitialized_transformers[self.transformer_name](**args)

    def test_weights_column_stored(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
    ):
        """Test that weights_column arg is saved to attribute."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["weights_column"] = "w"

        transformer = uninitialized_transformers[self.transformer_name](**args)

        assert transformer.weights_column == "w", "weights_column attribute not set"


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


class GenericCappingFitTests(GenericFitTests):
    """Fit tests for all capping transformers."""


class QuantileCappingFitTests(
    WeightColumnFitMixinTests,
    DummyWeightColumnMixinTests,
):
    """Fit tests specific to capping transformers which learn values from quantiles."""

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("values", "sample_weight", "quantiles", "expected_quantiles"),
        # quantiles use linear interpolation, which is manually replicated here where needed
        [
            # interpolation formula is val1+(val2-val1)/(cumweight%2-cumweight%1)*(quantile-cumweight%1)
            (
                [1, 2, 3],
                [1, 2, 1],
                [0.1, 0.5],
                [1, 1 + ((2 - 1) / (0.75 - 0.25)) * (0.5 - 0.25)],
            ),
            # repeat the above, but with an invalid weight
            # row to be filtered out
            (
                [1, 2, 3, 5],
                [1, 2, 1, -1],
                [0.1, 0.5],
                [1, 1 + ((2 - 1) / (0.75 - 0.25)) * (0.5 - 0.25)],
            ),  # lower value is 1 as this is the min in range
            (
                [1, 2, 3],
                None,
                [0.1, 0.5],
                [1, 1 + ((2 - 1) / (2 / 3 - 1 / 3)) * (0.5 - 1 / 3)],
            ),  # lower value is 1 as this is the min in range
            (
                [2, 4, 6, 8],
                [3, 2, 1, 1],
                [None, 0.5],
                [None, 2 + ((4 - 2) / (5 / 7 - 3 / 7)) * (0.5 - 3 / 7)],
            ),
            (
                [2, 4, 6, 8],
                None,
                [None, 0.5],
                [None, 2 + ((4 - 2) / (0.5 - 0.25)) * (0.5 - 0.25)],
            ),
            ([-1, -5, -10, 20, 30], [1, 2, 2, 2, 2], [0.1, None], [-10, None]),
            ([-1, -5, -10, 20, 40], None, [0.1, None], [-10, None]),
        ],
    )
    def test_fit_values(
        self,
        values,
        sample_weight,
        quantiles,
        expected_quantiles,
        minimal_attribute_dict,
        uninitialized_transformers,
        library,
        lazy,
    ):
        """Test that the capping values learnt in fit are as expected."""

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["quantiles"] = {"a": quantiles}
        args["weights_column"] = "w"

        transformer = uninitialized_transformers[self.transformer_name](**args)

        df_dict = {
            "a": values,
        }
        if sample_weight:
            df_dict["w"] = sample_weight

        else:
            transformer.weights_column = None

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        transformer.fit(_convert_to_lazy(df, lazy=lazy))

        actuals = transformer.quantile_capping_values["a"]

        actuals_dict = {"lower": None, "upper": None}
        names = actuals_dict.keys()

        # round to 1dp to avoid mismatches due to numerical precision
        for name, value in zip(names, actuals, strict=False):
            if value:
                actuals_dict[name] = np.round(value, 1)
            else:
                actuals_dict[name] = value

        for name, value in zip(names, expected_quantiles, strict=False):
            assert actuals_dict[name] == value, (
                f"unexpected capping values fit, for {name} value expected {value} but got {actuals_dict[name]}"
            )

    @pytest.mark.parametrize("lazy", [True, False])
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
        lazy,
    ):
        """Test error is thrown if all rows are filtered during fit.

        Some special handling is needed here, so felt cleaner to overload than to edit
        the usual mixin test of this name.
        """

        args = minimal_attribute_dict[self.transformer_name].copy()
        weight_column = "weight_column"
        args["quantiles"] = {"a": [0.01, 0.99]}
        args["weights_column"] = weight_column

        df = minimal_dataframe_lookup[self.transformer_name]
        uninitialized_transformer = uninitialized_transformers[self.transformer_name]

        df = nw.from_native(df)
        df = df.with_columns(nw.lit(0).alias("weight_column"))
        df = nw.to_native(df)

        transformer = uninitialized_transformer(**args)

        msg = re.escape(
            f"fit has failed for columns {transformer.columns}, it is possible that all rows are invalid - check for null/negative weights, all null columns, or other invalid conditions listed in the docstring"
        )
        with pytest.raises(ValueError, match=msg):
            transformer.fit(_convert_to_lazy(df, lazy), df["a"])


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------


class GenericCappingTransformTests:
    """Transform tests for all capping transformers.

    Test classes must also use ClipOutputMixin or NullOutputMixin, to provide
    the expected outputs.
    """

    def expected_df_2(self, library="pandas"):
        """Expected output from test_non_cap_column_left_untouched."""

        df_dict = {
            "a": [2, 2, 3, 4, 5, 6, 7, None],
            "b": ["a", "b", "c", "d", "e", "f", "g", None],
            "c": ["a", "b", "c", "d", "e", "f", "g", None],
        }

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        df = nw.from_native(df)
        df = df.with_columns(nw.col("c").cast(nw.Categorical))

        return df.to_native()

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_expected_output_min_and_max_combinations(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        library,
        from_json,
        lazy,
    ):
        """Test that capping is applied correctly in transform."""

        df = d.create_df_3(library=library)
        expected = self.expected_df_1(library=library)

        transformer = build_transformer_with_capping_values(
            self.transformer_name,
            self.cap_arg,
            {"a": [2, 5], "b": [None, 7], "c": [0, None]},
            minimal_attribute_dict,
            uninitialized_transformers,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer = _handle_from_json(transformer, from_json=from_json)

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy))

        assert_frame_equal_dispatch(_collect_frame(df_transformed, lazy), expected)

        # Check outcomes for single rows
        df = nw.from_native(df)
        expected = nw.from_native(expected)
        for i in range(len(df)):
            df_transformed_row = transformer.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy)
            )
            df_expected_row = expected[[i]].to_native()

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy),
                df_expected_row,
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_non_cap_column_left_untouched(
        self, initialized_transformers, library, from_json, lazy
    ):
        """Test that capping is applied only to specific columns, others remain the same."""

        df = d.create_df_4(library=library)

        expected = self.expected_df_2(library=library)

        transformer = initialized_transformers[self.transformer_name]

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer.fit(_convert_to_lazy(df, lazy=lazy))
        transformer = _handle_from_json(transformer, from_json)

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        # exclude transformed columns for this test
        columns_to_test = [
            col for col in df_transformed.columns if col not in transformer.columns
        ]

        assert_frame_equal_dispatch(
            _collect_frame(df_transformed, lazy)[columns_to_test],
            expected[columns_to_test],
        )

        # Check outcomes for single rows
        df = nw.from_native(df)
        expected = nw.from_native(expected)
        for i in range(len(df)):
            df_transformed_row = transformer.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy)
            )
            df_expected_row = expected[[i]].to_native()

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy)[columns_to_test],
                df_expected_row[columns_to_test],
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    def test_learnt_values_not_modified(
        self,
        initialized_transformers,
        library,
        from_json,
        lazy,
    ):
        """Test that the capping values (supplied or learnt in fit) are not changed in transform."""

        transformer = initialized_transformers[self.transformer_name]

        df = d.create_df_3(library=library)

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer.fit(_convert_to_lazy(df, lazy))
        transformer = _handle_from_json(transformer, from_json)

        fit_value = (
            "capping_values"
            if self.cap_arg == "capping_values"
            else "quantile_capping_values"
        )

        learnt_values = getattr(transformer, fit_value)

        transformer.transform(_convert_to_lazy(df, lazy))

        assert learnt_values == getattr(transformer, fit_value), (
            f"learnt_value {fit_value} changed by transform"
        )

        # Check outcomes for single rows
        df = nw.from_native(df)
        for i in range(len(df)):
            transformer.transform(_convert_to_lazy(df[[i]].to_native(), lazy))

            assert learnt_values == getattr(transformer, fit_value), (
                f"learnt_value {fit_value} changed by transform"
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("from_json", [True, False])
    def test_non_numeric_column_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        library,
        from_json,
        lazy,
    ):
        """Test that transform will raise an error if a column to transform is not numeric."""

        transformer = build_transformer_with_capping_values(
            self.transformer_name,
            self.cap_arg,
            {"a": [1, 2]},
            minimal_attribute_dict,
            uninitialized_transformers,
        )
        df = d.create_df_5(library=library)

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer = _handle_from_json(transformer, from_json)

        # convert column to non-numeric
        df = nw.from_native(df)
        native_backend = nw.get_native_namespace(df)
        df = df.with_columns(
            nw.new_series(
                name="a",
                values=["a"] * len(df),
                backend=native_backend,
            ),
        )

        with pytest.raises(
            TypeError,
            match=rf"{self.transformer_name}: The following columns are not numeric in X; \['a'\]",
        ):
            transformer.transform(_convert_to_lazy(df, lazy))


class QuantileCappingTransformTests:
    """Transform tests specific to capping transformers which learn values from quantiles."""

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_quantile_capping_values_not_fit_error(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        library,
        lazy,
    ):
        """Test that transform will raise an error if capping values have not been learnt in fit"""
        df = d.create_df_9(library=library)

        args = minimal_attribute_dict[self.transformer_name].copy()
        args["quantiles"] = {"a": [0.1, 0.2]}

        transformer = uninitialized_transformers[self.transformer_name](**args)

        # if transformer is not polars compatible, skip polars test
        if not transformer.polars_compatible and isinstance(df, pl.DataFrame):
            return

        with pytest.raises(
            ValueError,
            match=f"This {self.transformer_name} instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator",
        ):
            transformer.transform(_convert_to_lazy(df, lazy))


class CappingLazyYSupportTests:
    """Tests for lazy y support, for all capping transformers."""

    def _build_transformer(self, minimal_attribute_dict, uninitialized_transformers):
        """Build transformer with capping info valid for both capping modes."""
        args = minimal_attribute_dict[self.transformer_name].copy()
        args[self.cap_arg] = {"b": [0.1, 0.9]}

        # transformers which support both modes (deprecated transformers)
        # have both args in minimal_attribute_dict, but only one can be set
        for other_arg in {"capping_values", "quantiles"} - {self.cap_arg}:
            if other_arg in args:
                args[other_arg] = None

        return uninitialized_transformers[self.transformer_name](**args)

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_accepted(
        self, library, minimal_attribute_dict, uninitialized_transformers
    ):
        """Test that fit accepts LazyFrame for y parameter."""
        df_dict = {"a": [1, 2, 3, 4, 5], "b": [1.0, 2.0, 3.0, 4.0, 5.0]}
        df = dataframe_init_dispatch(df_dict, library)

        y_lazy = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})

        transformer = self._build_transformer(
            minimal_attribute_dict, uninitialized_transformers
        )

        # Fit should accept lazy y and not raise an error
        transformer.fit(df, y_lazy)

        assert transformer.is_fitted_, "transformer not fit"

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_consistent_with_eager_y(
        self, library, minimal_attribute_dict, uninitialized_transformers
    ):
        """Test that LazyFrame y produces same results as eager Series y."""
        df_dict = {"a": [1, 2, 3, 4, 5], "b": [1.0, 2.0, 3.0, 4.0, 5.0]}
        df = dataframe_init_dispatch(df_dict, library)

        y_lazy = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})
        y_eager = pl.Series("a", [1, 2, 3, 4, 5])

        transformer_lazy_y = self._build_transformer(
            minimal_attribute_dict, uninitialized_transformers
        )
        transformer_eager_y = self._build_transformer(
            minimal_attribute_dict, uninitialized_transformers
        )

        transformer_lazy_y.fit(df, y_lazy)
        transformer_eager_y.fit(df, y_eager)

        assert_frame_equal_dispatch(
            transformer_lazy_y.transform(df), transformer_eager_y.transform(df)
        )


class TestWeightedQuantile:
    """Tests for the weighted_quantile method, shared by the quantile capping transformers."""

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("values", "sample_weight", "quantiles", "expected_quantiles"),
        [
            (
                [1, 2, 3],
                [1, 1, 1],
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0],
            ),
            (
                [1, 2, 3],
                [0, 1, 0],
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            ),
            (
                [1, 2, 3],
                [1, 1, 0],
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
            ),
            (
                [1, 2, 3, 4, 5],
                [1, 1, 1, 1, 1],
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
            ),
            ([1, 2, 3, 4, 5], [1, 0, 1, 0, 1], [0, 0.5, 1.0], [1.0, 2.0, 5.0]),
        ],
    )
    def test_expected_output(
        self,
        values,
        sample_weight,
        quantiles,
        expected_quantiles,
        library,
    ):
        """Test that weighted_quantile gives the expected outputs."""
        x = QuantileCappingTransformer(quantiles={"a": [0.1, 0.9]})

        values_col = "values"
        weights_col = "weight"
        df_dict = {
            values_col: values,
            weights_col: sample_weight,
        }

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        actual = x.weighted_quantile(
            df,
            quantiles,
            values_column=values_col,
            weights_column=weights_col,
        )

        # round to 1dp to avoid mismatches due to numerical precision
        actual_rounded_1_dp = list(np.round(actual, 1))

        assert actual_rounded_1_dp == expected_quantiles, (
            "unexpected weighted quantiles calculated"
        )

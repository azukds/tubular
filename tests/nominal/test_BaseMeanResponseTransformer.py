from copy import deepcopy

import narwhals as nw
import numpy as np
import polars as pl
import pytest
from beartype.roar import BeartypeCallHintParamViolation
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from tests.base_tests import (
    ColumnStrListInitTests,
    DummyWeightColumnMixinTests,
    EmptyColumnsFitTransformPassTests,
    GenericFitTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
    WeightColumnFitMixinTests,
    WeightColumnInitMixinTests,
)
from tests.utils import (
    _check_if_skip_test,
    _convert_to_lazy,
    _handle_from_json,
    dataframe_init_dispatch,
)


class BaseMeanResponseTransformerInitTests(
    ColumnStrListInitTests, WeightColumnInitMixinTests
):
    """Tests for BaseMeanResponseTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MeanResponseTransformer"

    def test_prior_not_positive_int_error(self, uninitialized_transformers):
        """Test that an exception is raised if prior is not a positive int."""
        with pytest.raises(BeartypeCallHintParamViolation):
            uninitialized_transformers[self.transformer_name](prior=-1)


# Dataframe used exclusively in this testing script
def create_MeanResponseTransformer_test_df(library="pandas"):
    """Create DataFrame to use MeanResponseTransformer tests that correct values are.

    DataFrame column a is the response, the other columns are categorical columns
    of types; object, category, int, float, bool.

    """
    df_dict = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "b": ["a", "b", "c", "d", "e", "f"],
        "c": ["a", "b", "c", "d", "e", "f"],
        "d": [1, 2, 3, 4, 5, 6],
        "e": [1, 2, 3, 4, 5, 6],
        "f": [False, False, False, True, True, True],
        "multi_level_response": [
            "blue",
            "blue",
            "yellow",
            "yellow",
            "green",
            "green",
        ],
    }

    df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

    df = nw.from_native(df)
    df = df.with_columns(nw.col("c").cast(nw.Categorical))

    return df.to_native()


@pytest.fixture
def learnt_mapping_dict():
    full_dict = {}

    b_dict = {
        "b": {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0},
        "b_blue": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 0.0, "f": 0.0},
        "b_yellow": {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0, "e": 0.0, "f": 0.0},
        "b_green": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0, "e": 1.0, "f": 1.0},
    }

    # c matches b, but is categorical (see create_MeanResponseTransformer_test_df)
    c_dict = {
        "c" + suffix: b_dict["b" + suffix]
        for suffix in ["", "_blue", "_yellow", "_green"]
    }

    full_dict.update(b_dict)
    full_dict.update(c_dict)

    return full_dict


class BaseMeanResponseTransformerFitTests(
    GenericFitTests, WeightColumnFitMixinTests, DummyWeightColumnMixinTests
):
    "Tests for BaseMeanResponseTransformer.fit"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_weights_column_missing_error(
        self, library, lazy, uninitialized_transformers
    ):
        """Test that an exception is raised if weights_column is specified but not present in data for fit."""
        df = create_MeanResponseTransformer_test_df(library=library)

        x = uninitialized_transformers[self.transformer_name](
            weights_column="z", columns=["b", "d", "f"]
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        with pytest.raises(
            ValueError,
            match=r"weight col \(z\) is not present in columns of data",
        ):
            x.fit(
                _convert_to_lazy(df, lazy=lazy),
                df["a"],
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("with_invalid_weights", [True, False])
    @pytest.mark.parametrize(
        (
            "columns",
            "weights_values",
            "prior",
            "expected_mappings",
        ),
        [
            # no prior, no weight
            (
                ["b", "d", "f"],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                0,
                {
                    "b": {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0},
                    "d": {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 5.0, 6: 6.0},
                    "f": {False: 2.0, True: 5.0},
                },
            ),
            # no weight, prior
            (
                ["b", "d", "f"],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                5,
                {
                    "b": {
                        "a": 37 / 12,
                        "b": 13 / 4,
                        "c": 41 / 12,
                        "d": 43 / 12,
                        "e": 15 / 4,
                        "f": 47 / 12,
                    },
                    "d": {
                        1: 37 / 12,
                        2: 13 / 4,
                        3: 41 / 12,
                        4: 43 / 12,
                        5: 15 / 4,
                        6: 47 / 12,
                    },
                    "f": {False: 47 / 16, True: 65 / 16},
                },
            ),
            # weight, no prior
            (
                ["b", "d", "f"],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                0,
                {
                    "b": {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0},
                    "d": {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 5.0, 6: 6.0},
                    "f": {False: 14 / 6, True: 77 / 15},
                },
            ),
            # prior and weight
            (
                ["d", "f"],
                [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                5,
                {
                    "d": {1: 7 / 2, 2: 11 / 3, 3: 23 / 6, 4: 4.0, 5: 30 / 7, 6: 32 / 7},
                    "f": {False: 13 / 4, True: 50 / 11},
                },
            ),
        ],
    )
    def test_learnt_values(
        self,
        library,
        columns,
        weights_values,
        prior,
        expected_mappings,
        with_invalid_weights,
        lazy,
        uninitialized_transformers,
    ):
        """Test that the mean response values learnt during fit are expected."""
        df_dict = {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": ["a", "b", "c", "d", "e", "f"],
            "c": ["a", "b", "c", "d", "e", "f"],
            "d": [1, 2, 3, 4, 5, 6],
            "e": [1, 2, 3, 4, 5, 6],
            "f": [False, False, False, True, True, True],
            "multi_level_response": [
                "blue",
                "blue",
                "yellow",
                "yellow",
                "green",
                "green",
            ],
        }

        # use this argument to run the test again with
        # some extra rows which should just be filtered/have no
        # effect
        full_weights_values = deepcopy(
            weights_values
        )  # was having issues with fixture being overwritten
        if with_invalid_weights:
            extra_rows = {
                "a": [7.0, 8.0],
                "b": ["c", "b"],
                "c": ["d", "e"],
                "d": [1, 3],
                "e": [4, 5],
                "f": [False, True],
                "multi_level_response": ["yellow", "green"],
            }

            for key in df_dict:
                df_dict[key] += extra_rows[key]

            bad_weights = [-1, None]

            full_weights_values += bad_weights

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        df = nw.from_native(df)
        df = df.with_columns(nw.col("c").cast(nw.Categorical))

        df = nw.from_native(df)

        weights_column = "weights_column"
        df = df.with_columns(
            nw.new_series(
                name=weights_column, values=full_weights_values, backend=library
            ),
        ).to_native()

        x = uninitialized_transformers[self.transformer_name](
            columns=columns,
            prior=prior,
            weights_column=weights_column,
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        x.mappings = {}

        x.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        # mappings are stored as float32 by default, so convert expected
        # values to float32 before comparing
        expected_mappings = {
            col: {value: float(np.float32(val)) for value, val in mapping.items()}
            for col, mapping in expected_mappings.items()
        }

        assert x.mappings == expected_mappings, (
            f"mappings not learnt as expected, expected {expected_mappings} but got {x.mappings}"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("prior", [1, 3, 5, 7, 9, 11, 100])
    def test_prior_logic_without_weights(
        self, prior, library, lazy, uninitialized_transformers
    ):
        "Test that for prior>0 encodings are closer to global mean than for prior=0."
        df = create_MeanResponseTransformer_test_df(library=library)

        df = nw.from_native(df)
        weights_column = "weights_column"
        native_backend = nw.get_native_namespace(df)
        df = df.with_columns(
            nw.new_series(
                name=weights_column,
                values=[1, 1, 1, 2, 2, 2],
                backend=native_backend.__name__,
            ),
        )

        x_prior = uninitialized_transformers[self.transformer_name](
            columns=["d", "f"],
            prior=prior,
            weights_column=weights_column,
        )

        if _check_if_skip_test(x_prior, df, lazy=lazy):
            return

        x_no_prior = uninitialized_transformers[self.transformer_name](
            columns=["d", "f"],
            prior=0,
            weights_column=weights_column,
        )

        x_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        x_no_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        prior_mappings = x_prior.mappings

        no_prior_mappings = x_no_prior.mappings

        global_mean = sum(df[weights_column] * df["a"]) / sum(df[weights_column])

        for col in prior_mappings:
            for value in prior_mappings[col]:
                prior_encoding = prior_mappings[col][value]
                no_prior_encoding = no_prior_mappings[col][value]

                prior_mean_dist = np.abs(prior_encoding - global_mean)
                no_prior_mean_dist = np.abs(no_prior_encoding - global_mean)

                assert prior_mean_dist <= no_prior_mean_dist, (
                    "encodings using priors should be closer to the global mean than without"
                )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("low_weight", "high_weight"),
        [(1, 2), (2, 3), (3, 4), (10, 20)],
    )
    def test_prior_logic_for_weights(
        self, low_weight, high_weight, library, lazy, uninitialized_transformers
    ):
        "Test that for fixed prior a group with lower weight is moved closer to the global mean than one with higher weight."
        df = create_MeanResponseTransformer_test_df(library=library)

        df = nw.from_native(df)
        weights_column = "weights_column"
        native_backend = nw.get_native_namespace(df)

        # column f looks like [False, False, False, True, True, True]
        df = df.with_columns(
            nw.new_series(
                name=weights_column,
                values=[
                    low_weight,
                    low_weight,
                    low_weight,
                    high_weight,
                    high_weight,
                    high_weight,
                ],
                backend=native_backend.__name__,
            ),
        )

        x_prior = uninitialized_transformers[self.transformer_name](
            columns=["f"],
            prior=5,
            weights_column=weights_column,
        )

        if _check_if_skip_test(x_prior, df, lazy=lazy):
            return

        x_no_prior = uninitialized_transformers[self.transformer_name](
            columns=["f"],
            prior=0,
            weights_column=weights_column,
        )

        x_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        x_no_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        prior_mappings = x_prior.mappings

        no_prior_mappings = x_no_prior.mappings

        global_mean = sum(df["a"] * df[weights_column]) / sum(df[weights_column])

        low_weight_prior_encoding = prior_mappings["f"][False]
        high_weight_prior_encoding = prior_mappings["f"][True]

        low_weight_no_prior_encoding = no_prior_mappings["f"][False]
        high_weight_no_prior_encoding = no_prior_mappings["f"][True]

        low_weight_prior_mean_dist = np.abs(low_weight_prior_encoding - global_mean)
        high_weight_prior_mean_dist = np.abs(high_weight_prior_encoding - global_mean)

        low_weight_no_prior_mean_dist = np.abs(
            low_weight_no_prior_encoding - global_mean,
        )
        high_weight_no_prior_mean_dist = np.abs(
            high_weight_no_prior_encoding - global_mean,
        )

        # check low weight group has been moved further towards mean than high weight group by prior, i.e
        # that the distance remaining is a smaller proportion of the no prior distance
        low_ratio = low_weight_prior_mean_dist / low_weight_no_prior_mean_dist
        high_ratio = high_weight_prior_mean_dist / high_weight_no_prior_mean_dist
        assert low_ratio <= high_ratio, (
            "encodings for categories with lower weights should be moved closer to the global mean than those with higher weights, for fixed prior"
        )


def expected_df_1(library="pandas"):
    """Expected output for single level response."""

    df_dict = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "b": [1, 2, 3, 4, 5, 6],
        "c": ["a", "b", "c", "d", "e", "f"],
        "d": [1, 2, 3, 4, 5, 6],
        "e": [1, 2, 3, 4, 5, 6],
        "f": [2, 2, 2, 5, 5, 5],
        "multi_level_response": [
            "blue",
            "blue",
            "yellow",
            "yellow",
            "green",
            "green",
        ],
    }

    df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

    df = nw.from_native(df)
    df = df.with_columns(nw.col("c").cast(nw.Categorical))

    return df.to_native()


def expected_df_2(library="pandas"):
    """Expected output for response with level = blue."""

    df_dict = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "c": ["a", "b", "c", "d", "e", "f"],
        "d": [1, 2, 3, 4, 5, 6],
        "e": [1, 2, 3, 4, 5, 6],
        "multi_level_response": [
            "blue",
            "blue",
            "yellow",
            "yellow",
            "green",
            "green",
        ],
        "b_blue": [1, 1, 0, 0, 0, 0],
        "f_blue": [2 / 3, 2 / 3, 2 / 3, 0, 0, 0],
    }

    df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

    df = nw.from_native(df)
    df = df.with_columns(nw.col("c").cast(nw.Categorical))

    return df.to_native()


def expected_df_3(library="pandas"):
    """Expected output for response with level = 'all'."""

    df_dict = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "c": ["a", "b", "c", "d", "e", "f"],
        "d": [1, 2, 3, 4, 5, 6],
        "e": [1, 2, 3, 4, 5, 6],
        "multi_level_response": [
            "blue",
            "blue",
            "yellow",
            "yellow",
            "green",
            "green",
        ],
        "b_blue": [1, 1, 0, 0, 0, 0],
        "f_blue": [2 / 3, 2 / 3, 2 / 3, 0.0, 0.0, 0.0],
        "b_green": [0, 0, 0, 0, 1, 1],
        "f_green": [0.0, 0.0, 0.0, 2 / 3, 2 / 3, 2 / 3],
        "b_yellow": [0, 0, 1, 1, 0, 0],
        "f_yellow": [1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3],
    }

    df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

    df = nw.from_native(df)
    df = df.with_columns(nw.col("c").cast(nw.Categorical))

    return df.to_native()


class BaseMeanResponseTransformerTransformTests(GenericTransformTests):
    """Tests for BaseMeanResponseTransformerTransform.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseMeanResponseTransformerTransform"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_learnt_values_not_modified(
        self, library, from_json, lazy, uninitialized_transformers
    ):
        """Test that the mappings from fit are not changed in transform."""
        df = create_MeanResponseTransformer_test_df(library=library)

        x = uninitialized_transformers[self.transformer_name](columns="b")

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        x2 = uninitialized_transformers[self.transformer_name](columns="b")

        x2.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        x2 = _handle_from_json(x2, from_json)

        x2.transform(_convert_to_lazy(df, lazy=lazy))

        assert x.mappings == x2.mappings, (
            "Mean response values not changed in transform"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_works_for_integer_learnt_values(
        self, library, from_json, lazy, uninitialized_transformers
    ):
        """Test that type hints allow integer learnt values."""

        df = create_MeanResponseTransformer_test_df(library=library)

        x = uninitialized_transformers[self.transformer_name](columns="b")

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        x.mappings = {"b": {"a": 1}}
        x.return_dtypes = {"b": "Float64"}
        x.column_to_encoded_columns = {"b": ["b"]}
        x.encoded_columns = ["b"]
        x.unseen_levels_encoding_dict = {"b": 1}
        x.unseen_level_handling = "median"

        x.transform(_convert_to_lazy(df, lazy=lazy))


class BaseMeanResponseTransformerOtherBaseBehaviourTests(
    OtherBaseBehaviourTests, EmptyColumnsFitTransformPassTests
):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_not_fitted_handling(self, library, uninitialized_transformers):
        """Test that sklearn not_fitted attr behaves as expected."""
        df = create_MeanResponseTransformer_test_df(library=library)

        x = uninitialized_transformers[self.transformer_name](columns="b")
        pipeline = Pipeline([(self.transformer_name, x)])

        pipeline.fit(df, df["a"])

        pipeline.transform(df)
        # Transform should work
        result = pipeline.transform(df)
        assert result is not None

        # Delete is_fitted_ from the transformer
        del x.is_fitted_

        # Now transform should raise NotFittedError
        with pytest.raises(NotFittedError):
            pipeline.transform(df)

    def test_to_json_works_with_nulls(self, uninitialized_transformers):
        """Test that to_json does not error with null mapping values"""

        x = uninitialized_transformers[self.transformer_name](columns="a")
        x.mappings = {"a": {"a": None, None: 1}}
        x.return_dtypes = {"a": "String"}
        x.column_to_encoded_columns = {"a": ["a"]}
        x.encoded_columns = ["a"]

        x.to_json()


class BaseMeanResponseTransformerLazyYSupportTests:
    """Tests for lazy y support in BaseMeanResponseTransformer."""

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_accepted(self, library, uninitialized_transformers):
        """Test that MeanResponseTransformer accepts LazyFrame for y parameter."""
        df_dict = {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": ["x", "y", "x", "y", "x", "y"],
        }
        df = dataframe_init_dispatch(df_dict, library)

        y_lazy = pl.LazyFrame({"target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})

        transformer = uninitialized_transformers[self.transformer_name](columns="b")

        # Fit should accept lazy y and not raise an error
        transformer.fit(df, y_lazy)

        assert transformer.is_fitted_
        assert transformer.mappings is not None
        assert len(transformer.mappings.keys()) != 0, (
            "transformer has not fitted on lazy y"
        )

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_consistent_with_eager_y(self, library, uninitialized_transformers):
        """Test that LazyFrame y produces same results as eager Series y."""
        df_dict = {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": ["x", "y", "x", "y", "x", "y"],
        }
        df = dataframe_init_dispatch(df_dict, library)
        y_series = df["a"]

        transformer_lazy = uninitialized_transformers[self.transformer_name](
            columns="b"
        )
        transformer_eager = uninitialized_transformers[self.transformer_name](
            columns="b"
        )

        y_lazy = pl.LazyFrame({"target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})

        # Fit with lazy y
        transformer_lazy.fit(df, y_lazy)

        # Fit with eager y
        transformer_eager.fit(df, y_series)

        # Mappings should be identical
        assert transformer_lazy.mappings == transformer_eager.mappings

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_x_and_y_consistent_with_eager(
        self, library, uninitialized_transformers
    ):
        """Test that LazyFrame X and lazy y produce same results as eager inputs."""
        df_dict = {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": ["x", "y", "x", "y", "x", "y"],
        }
        df = dataframe_init_dispatch(df_dict, library)
        df_lazy = df.lazy()
        y_lazy = df[["a"]].lazy()

        transformer_lazy = uninitialized_transformers[self.transformer_name](
            columns="b"
        )
        transformer_eager = uninitialized_transformers[self.transformer_name](
            columns="b"
        )

        # Fit with lazy X and lazy y
        transformer_lazy.fit(df_lazy, y_lazy)

        # Fit with eager X and eager y
        transformer_eager.fit(df, df["a"])

        assert transformer_lazy.mappings == transformer_eager.mappings

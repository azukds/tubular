from copy import deepcopy
from itertools import product

import narwhals as nw
import numpy as np
import pytest

from tests.nominal.test_BaseMeanResponseTransformer import (
    BaseMeanResponseTransformerFitTests,
    BaseMeanResponseTransformerInitTests,
    BaseMeanResponseTransformerLazyYSupportTests,
    BaseMeanResponseTransformerOtherBaseBehaviourTests,
    BaseMeanResponseTransformerTransformTests,
    create_MeanResponseTransformer_test_df,
    expected_df_2,
    expected_df_3,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
    dataframe_init_dispatch,
)
from tubular.mapping import BaseMappingTransformer
from tubular.nominal import MultiClassMeanResponseTransformer


@pytest.fixture
def learnt_mapping_dict():
    full_dict = {}

    b_dict = {
        "b_blue": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 0.0, "f": 0.0},
        "b_yellow": {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0, "e": 0.0, "f": 0.0},
        "b_green": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0, "e": 1.0, "f": 1.0},
    }

    # c matches b, but is categorical (see create_MeanResponseTransformer_test_df)
    c_dict = {
        "c" + suffix: b_dict["b" + suffix] for suffix in ["_blue", "_yellow", "_green"]
    }

    full_dict.update(b_dict)
    full_dict.update(c_dict)

    return full_dict


class TestInit(BaseMeanResponseTransformerInitTests):
    """Tests for MultiClassMeanResponseTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MultiClassMeanResponseTransformer"


class TestFit(BaseMeanResponseTransformerFitTests):
    """Tests for MultiClassMeanResponseTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MultiClassMeanResponseTransformer"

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
                ["a", "b"],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                0,
                {
                    "a_blue": {"a": 1.0, "b": 1.0, "c": 0, "d": 0, "e": 1.0, "f": 0},
                    "a_yellow": {"a": 0, "b": 0, "c": 1.0, "d": 1.0, "e": 0, "f": 1.0},
                    "b_blue": {1: 1.0, 2: 1.0, 3: 0, 4: 0, 5: 1.0, 6: 0},
                    "b_yellow": {1: 0, 2: 0, 3: 1.0, 4: 1.0, 5: 0, 6: 1.0},
                },
            ),
            # no weight, prior
            (
                ["b", "c"],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                5,
                {
                    "b_blue": {
                        1: (1 + 5 * 1 / 2) / (1 + 5),
                        2: (1 + 5 * 1 / 2) / (1 + 5),
                        3: (5 * 1 / 2) / (1 + 5),
                        4: (5 * 1 / 2) / (1 + 5),
                        5: (1 + 5 * 1 / 2) / (1 + 5),
                        6: (5 * 1 / 2) / (1 + 5),
                    },
                    "b_yellow": {
                        1: (5 * 1 / 2) / (1 + 5),
                        2: (5 * 1 / 2) / (1 + 5),
                        3: (1 + 5 * 1 / 2) / (1 + 5),
                        4: (1 + 5 * 1 / 2) / (1 + 5),
                        5: (5 * 1 / 2) / (1 + 5),
                        6: (1 + 5 * 1 / 2) / (1 + 5),
                    },
                    "c_blue": {
                        False: (1 + 1 + 5 * 1 / 2) / (3 + 5),
                        True: (1 + 5 * 1 / 2) / (3 + 5),
                    },
                    "c_yellow": {
                        False: (1 + 5 * 1 / 2) / (3 + 5),
                        True: (1 + 1 + 5 * 1 / 2) / (3 + 5),
                    },
                },
            ),
            # weight, no prior
            (
                ["a", "c"],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                0,
                {
                    "a_blue": {
                        "a": 1.0,
                        "b": 1.0,
                        "c": 0,
                        "d": 0,
                        "e": 1.0,
                        "f": 0,
                    },
                    "a_yellow": {
                        "a": 0,
                        "b": 0,
                        "c": 1.0,
                        "d": 1.0,
                        "e": 0,
                        "f": 1.0,
                    },
                    "c_blue": {
                        False: 3 / 6,
                        True: 5 / 15,
                    },
                    "c_yellow": {
                        False: 3 / 6,
                        True: 10 / 15,
                    },
                },
            ),
            # prior and weight
            (
                ["b", "c"],
                [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                5,
                {
                    "b_blue": {
                        # blue global weight is 4/9
                        1: (1 + 5 * 4 / 9) / (5 + 1),
                        2: (1 + 5 * 4 / 9) / (5 + 1),
                        3: (5 * 4 / 9) / (5 + 1),
                        4: (5 * 4 / 9) / (5 + 2),
                        5: (2 + 5 * 4 / 9) / (5 + 2),
                        6: (5 * 4 / 9) / (5 + 2),
                    },
                    "b_yellow": {
                        # yellow global weight is 5/9
                        1: (5 * 5 / 9) / (5 + 1),
                        2: (5 * 5 / 9) / (5 + 1),
                        3: (1 + 5 * 5 / 9) / (5 + 1),
                        4: (2 + 5 * 5 / 9) / (5 + 2),
                        5: (5 * 5 / 9) / (5 + 2),
                        6: (2 + 5 * 5 / 9) / (5 + 2),
                    },
                    "c_blue": {
                        False: (1 + 1 + 5 * 4 / 9) / (5 + 3),
                        True: (2 + 5 * 4 / 9) / (5 + 6),
                    },
                    "c_yellow": {
                        False: (1 + 5 * 5 / 9) / (5 + 3),
                        True: (2 + 2 + 5 * 5 / 9) / (5 + 6),
                    },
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
            "a": ["a", "b", "c", "d", "e", "f"],
            "b": [1, 2, 3, 4, 5, 6],
            "c": [False, False, False, True, True, True],
            "multi_level_response": [
                "blue",
                "blue",
                "yellow",
                "yellow",
                "blue",
                "yellow",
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
                "a": ["c", "b"],
                "b": [1, 3],
                "c": [False, True],
                "multi_level_response": ["yellow", "blue"],
            }

            for key in df_dict:
                df_dict[key] += extra_rows[key]

            bad_weights = [-1, None]

            full_weights_values += bad_weights

        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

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

        x.fit(_convert_to_lazy(df, lazy=lazy), df["multi_level_response"])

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
    @pytest.mark.parametrize(
        ("level", "target_column"),
        [
            ("all", "multi_level_response"),
            (["yellow", "blue"], "multi_level_response"),
        ],
    )
    def test_response_column_nulls_error(
        self,
        level,
        target_column,
        library,
        lazy,
    ):
        """Test that an exception is raised if nulls are present in response_column."""
        df = create_MeanResponseTransformer_test_df(library=library)

        df = nw.from_native(df)
        df = df.with_columns(
            nw.new_series(
                name=target_column,
                values=[*[1.0] * (len(df) - 1), None],
                backend=library,
            ),
        )
        df = nw.to_native(df)

        x = MultiClassMeanResponseTransformer(
            columns=["b"],
            level=level,
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        with pytest.raises(
            ValueError,
            match="MultiClassMeanResponseTransformer: y has 1 null values",
        ):
            x.fit(_convert_to_lazy(df, lazy=lazy), df[target_column])

    def test_correct_mappings_stored_numeric_response(
        self,
    ):
        "Overload unneeded test from base class."
        return

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("level", "target_column"),
        [
            (["blue"], "multi_level_response"),
            ("all", "multi_level_response"),
            (["yellow", "blue"], "multi_level_response"),
        ],
    )
    def test_correct_mappings_stored_categorical_response(
        self,
        learnt_mapping_dict,
        level,
        target_column,
        library,
        lazy,
    ):
        "Test that the mapping dictionary created in fit has the correct keys and values."
        df = create_MeanResponseTransformer_test_df(library=library)
        columns = ["b", "c"]
        x = MultiClassMeanResponseTransformer(
            columns=columns,
            level=level,
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df[target_column])

        df = nw.from_native(df)

        if level == "all":
            expected_created_cols = {
                prefix + "_" + suffix
                for prefix, suffix in product(
                    columns,
                    df[target_column].unique().to_list(),
                )
            }

        else:
            expected_created_cols = {
                prefix + "_" + suffix for prefix, suffix in product(columns, level)
            }
        assert set(x.encoded_columns) == expected_created_cols, (
            "Stored encoded columns are not as expected"
        )

        for column in x.encoded_columns:
            actual = x.mappings[column]
            expected = learnt_mapping_dict[column]
            assert actual == expected

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_missing_categories_ignored(self, library, lazy):
        "test that where a categorical column has missing levels, these do not make it into the encoding dict"

        df = create_MeanResponseTransformer_test_df(library=library)
        unobserved_value = "a"
        df = nw.from_native(df)
        df = df.filter(nw.col("c") == unobserved_value)
        df = nw.to_native(df)

        target_column = "e"
        x = MultiClassMeanResponseTransformer(
            columns=["c"],
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df[target_column])

        assert unobserved_value not in x.mappings, (
            "MultiClassMeanResponseTransformer should ignore unobserved levels"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("column_type", ["cat", "object", "default"])
    @pytest.mark.parametrize("prior", [3, 0])
    def test_simple_prior_cases(
        self, library, column_type, prior, lazy, uninitialized_transformers
    ):
        "Test simple cases using prior logic (adapted from tests in old TestPriorRegularisation class)."

        column = "a"
        weights_column = "weight"
        target_values = ["cat", "dog", "cat", "dog"]
        x = uninitialized_transformers[self.transformer_name](
            columns=column, weights_column=weights_column, prior=prior
        )

        column_values = ["a", "b", "b", "a"]
        weight_values = [1, 2, 1, 2]
        df_dict = {column: column_values, weights_column: weight_values}
        df = dataframe_init_dispatch(dataframe_dict=df_dict, library=library)

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        y = nw.new_series(name="y", values=target_values, backend=library)

        if column_type == "cat":
            df = nw.from_native(df)
            df = df.with_columns(nw.col(column).cast(nw.Categorical))
            df = nw.to_native(df)
        elif column_type == "object" and library == "pandas":
            df["a"] = df["a"].astype("object")

        x.fit(X=_convert_to_lazy(df, lazy=lazy), y=y)

        # can see this from target_values and weight_values vars
        global_mean = {"cat": 1 / 3, "dog": 2 / 3}

        # formula: (weight*value + prior*global_mean)/(weight + prior)
        expected = {
            "a_cat": {
                "a": ((1 * 1 + 2 * 0 + prior * global_mean["cat"]) / (1 + 2 + prior)),
                "b": ((2 * 0 + 1 * 1 + prior * global_mean["cat"]) / (1 + 2 + prior)),
            },
            "a_dog": {
                "a": ((1 * 0 + 2 * 1 + prior * global_mean["dog"]) / (1 + 2 + prior)),
                "b": ((2 * 1 + 1 * 0 + prior * global_mean["dog"]) / (1 + 2 + prior)),
            },
        }

        # mappings are stored as float32 by default, so convert expected
        # values to float32 before comparing
        expected = {
            col: {value: float(np.float32(val)) for value, val in mapping.items()}
            for col, mapping in expected.items()
        }

        output = x.mappings

        assert output == expected, (
            f"output of _prior_regularisation not as expected, expected {expected} but got {output}"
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

        # overwrite target column to suit multilevel case
        df = df.with_columns(
            nw.new_series(
                name="a",
                values=["cat", "cat", "cat", "dog", "dog", "cat"],
                backend=native_backend.__name__,
            )
        )

        # column f looks like [False, False, False, True, True, True]
        # so by design, false has lower weight and true has higher weight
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

        global_mean = {
            "cat": (3 * low_weight + high_weight) / (3 * low_weight + 3 * high_weight),
            "dog": (2 * high_weight) / (3 * low_weight + 3 * high_weight),
        }

        # just run test for 'cat'
        low_weight_prior_encoding = prior_mappings["f_cat"][False]
        high_weight_prior_encoding = prior_mappings["f_cat"][True]

        low_weight_no_prior_encoding = no_prior_mappings["f_cat"][False]
        high_weight_no_prior_encoding = no_prior_mappings["f_cat"][True]

        low_weight_prior_mean_dist = np.abs(
            low_weight_prior_encoding - global_mean["cat"]
        )
        high_weight_prior_mean_dist = np.abs(
            high_weight_prior_encoding - global_mean["cat"]
        )

        low_weight_no_prior_mean_dist = np.abs(
            low_weight_no_prior_encoding - global_mean["cat"],
        )
        high_weight_no_prior_mean_dist = np.abs(
            high_weight_no_prior_encoding - global_mean["cat"],
        )

        # check low weight group has been moved further towards mean than high weight group by prior, i.e
        # that the distance remaining is a smaller proportion of the no prior distance
        low_ratio = low_weight_prior_mean_dist / low_weight_no_prior_mean_dist
        high_ratio = high_weight_prior_mean_dist / high_weight_no_prior_mean_dist
        assert low_ratio <= high_ratio, (
            "encodings for categories with lower weights should be moved closer to the global mean than those with higher weights, for fixed prior"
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

        # overwrite target column to suit multilevel case
        df = df.with_columns(
            nw.new_series(
                name="a",
                values=["cat", "cat", "cat", "dog", "dog", "cat"],
                backend=native_backend.__name__,
            )
        )

        x_prior = uninitialized_transformers[self.transformer_name](
            columns=["d", "f"],
            prior=prior,
            weights_column=weights_column,
        )

        if _check_if_skip_test(x_prior, df, lazy=lazy):
            return

        columns = ["d", "f"]

        x_no_prior = uninitialized_transformers[self.transformer_name](
            columns=columns,
            prior=0,
            weights_column=weights_column,
        )

        x_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        x_no_prior.fit(_convert_to_lazy(df, lazy=lazy), df["a"])

        prior_mappings = x_prior.mappings

        no_prior_mappings = x_no_prior.mappings

        global_mean = {
            "cat": 2 / 3,
            "dog": 1 / 2,
        }

        for level, global_mean_value in global_mean.items():
            for col in columns:
                for value in prior_mappings[col + "_" + level]:
                    prior_encoding = prior_mappings[col + "_" + level][value]
                    no_prior_encoding = no_prior_mappings[col + "_" + level][value]

                    prior_mean_dist = np.abs(prior_encoding - global_mean_value)
                    no_prior_mean_dist = np.abs(no_prior_encoding - global_mean_value)

                    assert prior_mean_dist <= no_prior_mean_dist, (
                        "encodings using priors should be closer to the global mean than without"
                    )


class TestTransform(BaseMeanResponseTransformerTransformTests):
    """Tests for MultiClassMeanResponseTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MultiClassMeanResponseTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        (
            "columns",
            "level",
            "mappings",
            "column_to_encoded_columns",
            "expected_getter",
        ),
        [
            # multi level, single level
            (
                ["b", "f"],
                ["blue"],
                {
                    "b_blue": {"a": 1, "b": 1, "c": 0, "d": 0, "e": 0, "f": 0},
                    "f_blue": {False: 2 / 3, True: 0.0},
                },
                {"b": ["b_blue"], "f": ["f_blue"]},
                expected_df_2,
            ),
            # multi level, all levels
            (
                ["b", "f"],
                "all",
                {
                    "b_blue": {"a": 1, "b": 1, "c": 0, "d": 0, "e": 0, "f": 0},
                    "b_yellow": {"a": 0, "b": 0, "c": 1, "d": 1, "e": 0, "f": 0},
                    "b_green": {"a": 0, "b": 0, "c": 0, "d": 0, "e": 1, "f": 1},
                    "f_blue": {False: 2 / 3, True: 0.0},
                    "f_yellow": {False: 1 / 3, True: 1 / 3},
                    "f_green": {False: 0.0, True: 2 / 3},
                },
                {
                    "b": ["b_blue", "b_yellow", "b_green"],
                    "f": ["f_blue", "f_yellow", "f_green"],
                },
                expected_df_3,
            ),
        ],
    )
    def test_expected_outputs(
        self,
        library,
        columns,
        level,
        mappings,
        column_to_encoded_columns,
        expected_getter,
        from_json,
        lazy,
    ):
        """Test that the output is expected from transform with various parametrized setups."""

        df = create_MeanResponseTransformer_test_df(library=library)
        expected = expected_getter(library=library)

        x = MultiClassMeanResponseTransformer(columns=columns, level=level)

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        # set the impute values dict directly rather than fitting x on df so test works with helpers
        x.mappings = mappings

        # mimic fit logics use of BaseMappingTransformer
        # use BaseMappingTransformer init to process args
        # extract null_mappings from mappings etc
        base_mapping_transformer = BaseMappingTransformer(
            mappings=mappings,
        )

        x.mappings = base_mapping_transformer.mappings
        x.mappings_from_null = base_mapping_transformer.mappings_from_null

        x.column_to_encoded_columns = column_to_encoded_columns
        x.response_levels = level
        x.encoded_columns = list(x.mappings.keys())
        x.return_dtypes = dict.fromkeys(x.encoded_columns, "Float32")

        x = _handle_from_json(x, from_json)

        df_transformed = x.transform(_convert_to_lazy(df, lazy=lazy))

        df_transformed = _collect_frame(df_transformed, lazy=lazy)

        expected = nw.from_native(expected)
        for col in x.encoded_columns:
            expected = expected.with_columns(
                nw.col(col).cast(getattr(nw, x.return_type)),
            )

        column_order = nw.from_native(df_transformed).columns

        df = nw.from_native(df)
        for col in columns:
            if col not in expected:
                expected = expected.with_columns(df[col] for col in columns)

        assert_frame_equal_dispatch(
            df_transformed,
            expected[column_order].to_native(),
        )

        # also test single row transform
        df = nw.from_native(df)

        for i in range(len(df)):
            df_transformed_row = x.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy=lazy)
            )
            df_expected_row = expected[[i]].to_native()

            column_order = nw.from_native(df_transformed_row).columns

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy=lazy),
                df_expected_row[column_order],
            )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        ("prior", "level", "target"),
        [
            (5, "all", "c"),
            (100, ["a", "b"], "c"),
        ],
    )
    def test_return_type_can_be_changed(
        self,
        prior,
        level,
        target,
        library,
        from_json,
        lazy,
    ):
        "Test that output return types are controlled by return_type param, this defaults to float32 so test float64 here"

        df = create_MeanResponseTransformer_test_df(library=library)

        columns = ["b", "d", "f"]
        x = MultiClassMeanResponseTransformer(
            columns=columns,
            return_type="Float64",
            prior=prior,
            level=level,
        )

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df[target])

        x = _handle_from_json(x, from_json)

        output_df = nw.from_native(x.transform(_convert_to_lazy(df, lazy=lazy)))

        output_df = _collect_frame(output_df, lazy=lazy)

        nw_df = nw.from_native(df)
        actual_levels = nw_df[target].unique().to_list() if level == "all" else level
        expected_created_cols = [
            prefix + "_" + suffix for prefix, suffix in product(columns, actual_levels)
        ]

        for col in expected_created_cols:
            expected_type = x.return_type
            actual_type = str(output_df[col].dtype)
            assert actual_type == expected_type, (
                f"{x.classname} should output columns with type determine by the return_type param, expected {expected_type} but got {actual_type}"
            )


class TestOtherBaseBehaviour(BaseMeanResponseTransformerOtherBaseBehaviourTests):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MultiClassMeanResponseTransformer"


class TestLazyYSupport(BaseMeanResponseTransformerLazyYSupportTests):
    """Tests for lazy y support in MultiClassMeanResponseTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "MultiClassMeanResponseTransformer"

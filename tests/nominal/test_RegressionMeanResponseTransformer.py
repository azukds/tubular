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
    expected_df_1,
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
from tubular.nominal import RegressionMeanResponseTransformer


class TestInit(BaseMeanResponseTransformerInitTests):
    """Tests for RegressionMeanResponseTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "RegressionMeanResponseTransformer"


class TestFit(BaseMeanResponseTransformerFitTests):
    """Tests for RegressionMeanResponseTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "RegressionMeanResponseTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_response_column_nulls_error(
        self,
        library,
        lazy,
    ):
        """Test that an exception is raised if nulls are present in response_column."""
        df = create_MeanResponseTransformer_test_df(library=library)
        target_column = "a"
        df = nw.from_native(df)
        df = df.with_columns(
            nw.new_series(
                name=target_column,
                values=[*[1.0] * (len(df) - 1), None],
                backend=library,
            ),
        )
        df = nw.to_native(df)

        x = RegressionMeanResponseTransformer(
            columns=["b"],
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        with pytest.raises(
            ValueError,
            match="RegressionMeanResponseTransformer: y has 1 null values",
        ):
            x.fit(_convert_to_lazy(df, lazy=lazy), df[target_column])

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_correct_mappings_stored_numeric_response(
        self,
        learnt_mapping_dict,
        library,
        lazy,
    ):
        "Test that the mapping dictionary created in fit has the correct keys and values."
        df = create_MeanResponseTransformer_test_df(library=library)
        columns = ["b", "c"]
        target_column = "a"
        x = RegressionMeanResponseTransformer(
            columns=columns,
        )

        if _check_if_skip_test(x, df, lazy=lazy):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df[target_column])

        assert x.columns == columns, "Columns attribute changed in fit"

        for column in x.columns:
            actual = x.mappings[column]
            expected = learnt_mapping_dict[column]
            assert actual == expected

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
        x = uninitialized_transformers[self.transformer_name](
            columns=column, weights_column=weights_column, prior=prior
        )

        target_values = [0, 1, 0, 1, 0]
        column_values = ["a", "b", "b", "b", "a"]
        weight_values = [1, 2, 1, 1, 2]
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

        # global mean is weighted by weights_column
        global_mean = sum(
            t * w for t, w in zip(target_values, weight_values, strict=True)
        ) / sum(weight_values)

        # formula: (weight*value + prior*global_mean)/(weight + prior)
        expected = {
            "a": {
                "a": ((1 * 0 + 2 * 0 + prior * global_mean) / (1 + 2 + prior)),
                "b": (2 * 1 + 1 * 0 + 1 * 1 + prior * global_mean)
                / (2 + 1 + 1 + prior),
            }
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


class TestTransform(BaseMeanResponseTransformerTransformTests):
    """Tests for RegressionMeanResponseTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "RegressionMeanResponseTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize(
        (
            "columns",
            "mappings",
            "column_to_encoded_columns",
            "expected_getter",
        ),
        [
            # binary response
            (
                ["b", "d", "f"],
                {
                    "b": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6},
                    "d": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6},
                    "f": {False: 2, True: 5},
                },
                {"b": ["b"], "d": ["d"], "f": ["f"]},
                expected_df_1,
            ),
        ],
    )
    def test_expected_outputs(
        self,
        library,
        columns,
        mappings,
        column_to_encoded_columns,
        expected_getter,
        from_json,
        lazy,
    ):
        """Test that the output is expected from transform with various parametrized setups."""

        df = create_MeanResponseTransformer_test_df(library=library)
        expected = expected_getter(library=library)

        x = RegressionMeanResponseTransformer(columns=columns)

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
    def test_return_type_can_be_changed(
        self,
        library,
        from_json,
        lazy,
    ):
        "Test that output return types are controlled by return_type param, this defaults to float32 so test float64 here"

        df = create_MeanResponseTransformer_test_df(library=library)
        prior = 1
        target = "a"
        columns = ["b", "d", "f"]
        x = RegressionMeanResponseTransformer(
            columns=columns,
            return_type="Float64",
            prior=prior,
        )

        if _check_if_skip_test(x, df, lazy=lazy, from_json=from_json):
            return

        x.fit(_convert_to_lazy(df, lazy=lazy), df[target])

        x = _handle_from_json(x, from_json)

        output_df = nw.from_native(x.transform(_convert_to_lazy(df, lazy=lazy)))

        output_df = _collect_frame(output_df, lazy=lazy)

        expected_created_cols = columns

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
        cls.transformer_name = "RegressionMeanResponseTransformer"


class TestLazyYSupport(BaseMeanResponseTransformerLazyYSupportTests):
    """Tests for lazy y support in RegressionMeanResponseTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "RegressionMeanResponseTransformer"


class TestContinuousResponse:
    """Tests that RegressionMeanResponseTransformer supports continuous targets."""

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_continuous_target_encoded_as_mean(self, library):
        """Test levels are mapped to the mean of a non-binary numeric target."""
        df = dataframe_init_dispatch(
            {"a": ["x", "x", "y", "y"], "target": [1.5, 2.5, 10.0, 20.0]},
            library,
        )

        transformer = RegressionMeanResponseTransformer(
            columns=["a"],
            return_type="Float64",
        )
        transformer.fit(df[["a"]], df["target"])

        assert transformer.mappings["a"] == {"x": 2.0, "y": 15.0}

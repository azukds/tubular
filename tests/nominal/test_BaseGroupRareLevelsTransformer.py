import re

import narwhals as nw
import pandas as pd
import polars as pl
import pytest
from beartype.roar import BeartypeCallHintParamViolation
from test_BaseNominalTransformer import (
    GenericNominalTransformTests,
)

import tests.test_data as d
from tests.base_tests import (
    ColumnStrListInitTests,
    DummyWeightColumnMixinTests,
    GenericFitTests,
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


def create_group_rare_levels_test_df_with_invalid_weights(library="pandas"):
    """test df to use for fit tests of GroupRareLevelsTransformer"""

    df_dict = {
        # the two rows on the end are invalid weights, so these
        # rows will be ignored
        "a": [2, 2, 2, 2, 0, 2, 2, 2, 3, 3, -1, -20],
        "b": ["a", "a", "a", "d", "e", "f", "g", None, None, None, "z", "x"],
        "c": ["a", "b", "c", "d", "f", "f", "f", "g", "g", None, "i", "j"],
    }

    df = dataframe_init_dispatch(df_dict, library)

    df = nw.from_native(df)
    df = df.with_columns(nw.col("c").cast(nw.dtypes.Categorical))

    return df.to_native()


def create_group_rare_levels_test_df(library, cat: bool = False):
    """test df to use for fit tests of GroupRareLevelsTransformer"""

    df_dict = {
        "a": [2, 2, 2, 2, 0, 2, 2, 2, 3, 3],
        "b": ["a", "a", "a", "d", "e", "f", "g", None, None, None],
        "c": ["a", "b", "c", "d", "f", "f", "f", "g", "g", None],
    }

    df = dataframe_init_dispatch(df_dict, library)

    df = nw.from_native(df)
    if cat:
        df = df.with_columns(nw.col(["b", "c"]).cast(nw.dtypes.Categorical))

    return df.to_native()


class BaseGroupRareLevelsTransformerInitTests(
    ColumnStrListInitTests, WeightColumnInitMixinTests
):
    """Tests for GroupRareLevelsTransformer.init()."""

    @pytest.mark.parametrize("cut_off_percent", [0.1, {"a": 0.1, "b": 0.1}])
    def test_cut_off_percent_float_dict(
        self, uninitialized_transformers, cut_off_percent
    ):
        """Test that either way of supplying cut_off_percent works."""
        transformer = uninitialized_transformers[self.transformer_name](
            columns=["a", "b"], cut_off_percent=cut_off_percent
        )
        expected = {"a": 0.1, "b": 0.1}
        assert transformer.cut_off_percent == expected

    def test_cut_off_percent_not_float_error(self, uninitialized_transformers):
        """Test that an exception is raised if cut_off_percent is not an float."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                columns="a", cut_off_percent="a"
            )

    @pytest.mark.parametrize(
        ("cut_off_percent", "error_msg"),
        [
            (
                {"a": 0.1, "b": 0.1, "non_existent": 0.1},
                "remove unselected columns ['non_existent']",
            ),
            ({"a": 0.1}, "missing columns ['b']"),
        ],
    )
    def test_cut_off_percent_dict_not_matching_columns(
        self, uninitialized_transformers, cut_off_percent, error_msg
    ):
        """Test that an exception is raised if cut_off_percent does not match columns."""
        with pytest.raises(
            ValueError, match=re.escape(f"invalid cut_off_percent; {error_msg}")
        ):
            uninitialized_transformers[self.transformer_name](
                columns=["a", "b"], cut_off_percent=cut_off_percent
            )

    def test_cut_off_percent_negative_error(self, uninitialized_transformers):
        """Test that an exception is raised if cut_off_percent is negative."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                columns="a", cut_off_percent=-1.0
            )

    def test_cut_off_percent_gt_one_error(self, uninitialized_transformers):
        """Test that an exception is raised if cut_off_percent is greater than 1."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                columns="a", cut_off_percent=2.0
            )

    def test_record_rare_levels_not_bool_error(self, uninitialized_transformers):
        """Test that an exception is raised if record_rare_levels is not a bool."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                columns="a", record_rare_levels=2
            )

    def test_unseen_levels_to_rare_not_bool_error(self, uninitialized_transformers):
        """Test that an exception is raised if unseen_levels_to_rare is not a bool."""
        with pytest.raises(
            BeartypeCallHintParamViolation,
        ):
            uninitialized_transformers[self.transformer_name](
                columns="a", unseen_levels_to_rare=2
            )


class BaseGroupRareLevelsTransformerFitTests(
    GenericFitTests, WeightColumnFitMixinTests, DummyWeightColumnMixinTests
):
    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_training_data_levels_stored(
        self, lazy, uninitialized_transformers, minimal_dataframe_lookup
    ):
        """Test that the levels present in the training data are stored if unseen_levels_to_rare is false"""
        df = minimal_dataframe_lookup[self.transformer_name]
        df = nw.from_native(df)
        nulls_filtered_df = df.filter(~nw.col("b").is_null()).to_native()

        expected_training_data_levels = {"b": sorted(set(nulls_filtered_df["b"]))}

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b"], unseen_levels_to_rare=False
        )

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        transformer.fit(_convert_to_lazy(df, lazy=lazy))

        assert expected_training_data_levels == transformer.training_data_levels, (
            "Training data values not correctly stored when unseen_levels_to_rare is false"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_error_object_dtype(
        self,
        lazy,
        uninitialized_transformers,
        library,
    ) -> None:
        """Test that the transformer raises an error for a pl.Object column."""

        if library == "polars":
            df = pl.DataFrame(
                {"object": ["a", "b", "a", "a"]},
                schema={"object": pl.Object},
            )
        else:
            df = pd.DataFrame({"object": [True, False, None]})

        transformer = uninitialized_transformers[self.transformer_name](
            columns=list(df.columns),
            cut_off_percent=0.3,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        bad_types = {"object": nw.Object}
        allowed = "/".join(t.__name__ for t in transformer.allowed_types)
        msg = f"{transformer.classname()}: transformer can only handle {allowed} type columns but got columns with types {bad_types}"

        with pytest.raises(
            TypeError,
            match=msg,
        ):
            transformer.fit(_convert_to_lazy(df, lazy=lazy))

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_learnt_values_weight(self, library, lazy, uninitialized_transformers):
        """Test that the impute values learnt during fit, using a weight, are expected."""
        df = create_group_rare_levels_test_df_with_invalid_weights(library=library)

        # first handle nulls
        df = nw.from_native(df)
        df = df.with_columns(
            nw.col("b").fill_null("a"),
            nw.col("c").fill_null("a"),
        )

        if self.transformer_name == "GroupRareCategoricalLevelsTransformer":
            categories = df["c"].unique()
            df = df.with_columns(
                nw.col("b").cast(nw.Categorical),
                nw.col("c").cast(nw.Enum(categories=categories)),
            )

        elif self.transformer_name == "GroupRareStringLevelsTransformer":
            df = df.with_columns(
                nw.col("b").cast(nw.String),
                nw.col("c").cast(nw.String),
            )

        df = df.to_native()

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b", "c"],
            cut_off_percent=0.3,
            weights_column="a",
        )

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        transformer.fit(_convert_to_lazy(df, lazy=lazy))

        expected = {"b": ["a"], "c": []}
        actual = transformer.non_rare_levels
        assert actual == expected, (
            f"non_rare_levels attribute not fit as expected, expected {expected} but got {actual}"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_learnt_values_no_weight(self, library, lazy, uninitialized_transformers):
        """Test that the impute values learnt during fit, without using a weight, are expected."""
        df = d.create_df_5(library=library)

        # first handle nulls
        df = nw.from_native(df)
        df = df.with_columns(
            nw.col("b").fill_null("a"),
            nw.col("c").fill_null("c"),
        )

        if self.transformer_name == "GroupRareCategoricalLevelsTransformer":
            categories = df["c"].unique()
            df = df.with_columns(
                nw.col("b").cast(nw.Categorical),
                nw.col("c").cast(nw.Enum(categories=categories)),
            )

        elif self.transformer_name == "GroupRareStringLevelsTransformer":
            df = df.with_columns(
                nw.col("b").cast(nw.String),
                nw.col("c").cast(nw.String),
            )

        df = df.to_native()

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b", "c"], cut_off_percent=0.2
        )

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        transformer.fit(_convert_to_lazy(df, lazy=lazy))

        expected = {"b": ["a"], "c": ["a", "c", "e"]}
        actual = transformer.non_rare_levels
        assert actual == expected, (
            f"non_rare_levels attribute not fit as expected, expected {expected} but got {actual}"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("col", ["a", "c"])
    def test_column_strlike_error(self, col, library, lazy, uninitialized_transformers):
        """Test that checks error is raised if transform is run on non-strlike columns."""
        df = d.create_df_10(library=library)

        transformer = uninitialized_transformers[self.transformer_name](
            columns=[col], rare_level_name="bla"
        )

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        bad_types = {"a": nw.Float64} if col == "a" else {"c": nw.Int64}
        allowed = "/".join(t.__name__ for t in transformer.allowed_types)
        msg = f"{transformer.classname()}: transformer can only handle {allowed} type columns but got columns with types {bad_types}"
        with pytest.raises(
            TypeError,
            match=msg,
        ):
            transformer.fit(_convert_to_lazy(df, lazy=lazy))

    # NOTE - have decided not to include the test for failed fit here,
    # as in the case of fitting on an empty df finding no rare/non-rare levels
    # is not actually an invalid result
    # (compare this to an imputer, were finding None as the imputation value
    # is nonsensical)


class BaseGroupRareLevelsTransformerTransformTests(GenericNominalTransformTests):
    def test_non_mappable_rows_exception_raised(self):
        """override test in GenericNominalTransformTests as not relevant to this transformer."""

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_learnt_values_not_modified(
        self, from_json, lazy, uninitialized_transformers, minimal_dataframe_lookup
    ):
        """Test that the non_rare_levels from fit are not changed in transform."""
        df = minimal_dataframe_lookup[self.transformer_name]

        transformer = uninitialized_transformers[self.transformer_name](columns=["b"])

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer.fit(df)
        transformer = _handle_from_json(transformer, from_json)

        transformer2 = uninitialized_transformers[self.transformer_name](columns=["b"])

        transformer2.fit(_convert_to_lazy(df, lazy=lazy))
        transformer2 = _handle_from_json(transformer2, from_json)
        transformer2.transform(_convert_to_lazy(df, lazy=lazy))

        actual = transformer2.non_rare_levels
        expected = transformer.non_rare_levels

        assert actual == expected, (
            f"non_rare_levels attr modified in transform, expected {expected} but got {actual}"
        )

    @pytest.fixture
    def cat_type(self):
        """Set up fixture that can be overridden in base classes that need this param."""
        return

    def expected_df_1(self, library: str, cat: bool):
        """Expected output for test_expected_output_no_weight."""
        df = d.create_df_6(library=library, cat=cat)
        df = nw.from_native(df)
        df = df.with_columns(
            nw.new_series(
                name="c",
                values=["a", "a", "c", "c", "e", "e", "rare", "rare", "rare", "e"],
                backend=library,
            )
        )
        if cat:
            return (
                nw.from_native(df)
                .with_columns(
                    nw.col("c").cast(nw.Categorical),
                )
                .to_native()
            )
        return df.to_native()

    def expected_df_2(self, library: str, cat: bool):
        """Expected output for test_expected_output_weight."""
        df = create_group_rare_levels_test_df(library=library, cat=cat)
        df = nw.from_native(df)
        df = df.with_columns(
            nw.new_series(
                name="b",
                values=["a", "a", "a", "rare", "rare", "rare", "rare", "a", "a", "a"],
                backend=library,
            )
        )
        if cat:
            return df.with_columns(nw.col(["b", "c"]).cast(nw.Categorical)).to_native()
        return df.to_native()

    def expected_df_3(self, library, cat: bool):
        """Expected output for test_expected_output_dict_cut_off_percent."""
        df = d.create_df_6(library=library, cat=cat)
        df = nw.from_native(df)
        df = df.with_columns(
            nw.new_series(
                name="b",
                values=["a", "a", "a", "rare", "e", "rare", "rare", "rare", "e", "e"],
                backend=library,
            ),
            nw.new_series(
                name="c",
                values=["a", "a", "c", "c", "e", "e", "rare", "rare", "rare", "e"],
                backend=library,
            ),
        )
        if cat:
            return df.with_columns(nw.col(["b", "c"]).cast(nw.Categorical)).to_native()
        return df.to_native()

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_expected_output_no_weight(
        self, library, from_json, lazy, uninitialized_transformers, cat_type
    ):
        """Test that the output is expected from transform."""
        cat = cat_type is not None
        df = d.create_df_6(library=library, cat=cat)

        # first handle nulls
        df = nw.from_native(df)
        df = df.with_columns(nw.col("c").fill_null("e"))
        if cat_type == "Enum":
            categories = df["c"].unique()
            df = df.with_columns(nw.col("c").cast(nw.Enum(categories=categories)))
        df = df.to_native()

        expected = self.expected_df_1(library=library, cat=cat)

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["c"], cut_off_percent=0.2
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        # set the mappging dict directly rather than fitting x on df so test works with decorators
        transformer.non_rare_levels = {"c": ["e", "c", "a"]}
        transformer.rare_levels_record = {}
        transformer.training_data_levels = {}
        transformer = _handle_from_json(transformer, from_json)
        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(
            _collect_frame(df_transformed, lazy=lazy), expected, check_categorical=False
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_expected_output_weight(
        self, library, from_json, lazy, uninitialized_transformers, cat_type
    ):
        """Test that the output is expected from transform, when weights are used."""
        cat = cat_type is not None
        df = create_group_rare_levels_test_df(library=library, cat=cat)

        # handle nulls
        df = nw.from_native(df)
        df = df.with_columns(nw.col("b").fill_null("a"))
        if cat_type == "Enum":
            categories = df["b"].unique()
            df = df.with_columns(nw.col("b").cast(nw.Enum(categories=categories)))
        df = df.to_native()

        expected = self.expected_df_2(library=library, cat=cat)

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b"],
            cut_off_percent=0.3,
            weights_column="a",
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        # set the mapping dict directly rather than fitting x on df so test works with decorators
        transformer.non_rare_levels = {"b": ["a"]}
        transformer.rare_levels_record = {}
        transformer.training_data_levels = {}
        transformer = _handle_from_json(transformer, from_json)
        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(_collect_frame(df_transformed, lazy=lazy), expected)

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_expected_output_dict_cut_off_percent(
        self, library, from_json, lazy, uninitialized_transformers, cat_type
    ):
        """Test that the output is expected from transform with dict cut_off_percent."""
        cat = cat_type is not None
        df = d.create_df_6(library=library, cat=cat)

        # first handle nulls
        df = nw.from_native(df)
        df = df.with_columns(nw.col(["b", "c"]).fill_null("e"))
        if cat_type == "Enum":
            for col in ["b", "c"]:
                categories = df[col].unique()
                df = df.with_columns(nw.col(col).cast(nw.Enum(categories=categories)))
        df = df.to_native()

        expected = self.expected_df_3(library=library, cat=cat)

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b", "c"], cut_off_percent={"b": 0.3, "c": 0.2}
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        # set the mapping dict directly rather than fitting x on df so test works with decorators
        transformer.non_rare_levels = {"b": ["a", "e"], "c": ["e", "c", "a"]}
        transformer.rare_levels_record = {}
        transformer.training_data_levels = {}
        transformer = _handle_from_json(transformer, from_json)
        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(
            _collect_frame(df_transformed, lazy=lazy), expected, check_categorical=False
        )

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_column_type_error(
        self, library, lazy, uninitialized_transformers, cat_type
    ):
        """Test that checks error is raised if transform is run on wrong-type columns."""
        cat = cat_type is not None
        df = d.create_df_6(library=library, cat=cat)

        # handle nulls
        df = nw.from_native(df)
        df = df.with_columns(nw.col("b").fill_null("a"))
        if cat_type == "Enum":
            categories = df["b"].unique()
            df = df.with_columns(nw.col("b").cast(nw.Enum(categories=categories)))
        df = df.to_native()

        transformer = uninitialized_transformers[self.transformer_name](columns=["b"])

        if _check_if_skip_test(transformer, df, lazy=lazy):
            return

        transformer.fit(df)
        # overwrite columns to non str-like before transform, to trigger error
        transformer.columns = ["a"]

        bad_types = {"a": nw.Float64}
        allowed = "/".join(t.__name__ for t in transformer.allowed_types)
        msg = f"{transformer.classname()}: transformer can only handle {allowed} type columns but got columns with types {bad_types}"
        with pytest.raises(
            TypeError,
            match=msg,
        ):
            transformer.transform(_convert_to_lazy(df, lazy=lazy))

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    def test_expected_output_unseen_levels_not_encoded(
        self, library, from_json, lazy, uninitialized_transformers, cat_type
    ):
        """Test that unseen levels are not encoded when unseen_levels_to_rare is false"""
        cat = cat_type is not None
        df = d.create_df_8(library=library, cat=cat)
        df = nw.from_native(df)
        if cat_type == "Enum":
            categories = df["b"].unique()
            df = df.with_columns(nw.col("b").cast(nw.Enum(categories=categories)))
        df = df.to_native()

        expected = ["w", "w", "rare", "rare", "unseen_level"]

        transformer = uninitialized_transformers[self.transformer_name](
            columns=["b"],
            cut_off_percent=0.3,
            unseen_levels_to_rare=False,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer.fit(df)
        transformer = _handle_from_json(transformer, from_json)

        df = nw.from_native(_convert_to_lazy(df, lazy=lazy))
        df = df.with_columns(
            nw.new_series(
                name="b",
                values=["w", "w", "z", "y", "unseen_level"],
                backend=library,
            ),
        )
        # keep as categorical type
        if cat:
            categories = _collect_frame(df, lazy=lazy)["b"].unique()
            df = df.with_columns(
                nw.col("b").cast(
                    nw.Enum(categories=categories)
                    if cat_type == "Enum"
                    else nw.Categorical
                )
            ).to_native()

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        actual = list(_collect_frame(df_transformed, lazy=lazy)["b"])

        assert actual == expected, (
            f"unseen level handling not working as expected, expected {expected} but got {actual}"
        )

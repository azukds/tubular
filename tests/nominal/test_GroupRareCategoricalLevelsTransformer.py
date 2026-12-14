import narwhals as nw
import polars as pl
import pytest

import tests.test_data as d
from tests.base_tests import (
    EmptyColumnsFitTransformPassTests,
    OtherBaseBehaviourTests,
)
from tests.nominal.test_BaseGroupRareLevelsTransformer import (
    BaseGroupRareLevelsTransformerFitTests,
    BaseGroupRareLevelsTransformerInitTests,
    BaseGroupRareLevelsTransformerTransformTests,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    dataframe_init_dispatch,
)
from tubular.nominal import GroupRareCategoricalLevelsTransformer


class TestInit(BaseGroupRareLevelsTransformerInitTests):
    """Tests for GroupRareCategoricalLevelsTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareCategoricalLevelsTransformer"


class TestFit(BaseGroupRareLevelsTransformerFitTests):
    """Tests for GroupRareCategoricalLevelsTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareCategoricalLevelsTransformer"


class TestTransform(BaseGroupRareLevelsTransformerTransformTests):
    """Tests for GroupRareCategoricalLevelsTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareCategoricalLevelsTransformer"

    @pytest.fixture(params=["Enum", "Categorical"])
    def cat_type(self, request):
        return request.param

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", ["True", "False"])
    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("cat_type", ["Enum", "Categorical"])
    def test_rare_categories_forgotten(self, library, from_json, lazy, cat_type):
        "test that for category dtype, categories encoded as rare are forgotten by series"

        df = d.create_df_8(library=library)
        column = "c"
        df = nw.from_native(df)
        if cat_type == "Enum":
            categories = df[column].unique()
            df = df.with_columns(nw.col(column).cast(nw.Enum(categories=categories)))
        df = df.to_native()

        transformer = GroupRareCategoricalLevelsTransformer(
            columns=column,
            cut_off_percent=0.25,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        expected_removed_cats = ["c", "b"]

        transformer.fit(_convert_to_lazy(df, lazy=lazy))
        transformer = _handle_from_json(transformer, from_json)

        output_df = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        output_df = _collect_frame(output_df, lazy=lazy)

        output_categories = (
            nw.from_native(output_df)[column].cat.get_categories().to_list()
        )

        for cat in expected_removed_cats:
            assert cat not in output_categories, (
                f"{transformer.classname} output columns should forget rare encoded categories, expected {cat} to be forgotten from column {column}"
            )


class TestLazyYSupport:
    """Tests for lazy y support in GroupRareCategoricalLevelsTransformer."""

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_accepted(self, library):
        """Test that GroupRareCategoricalLevelsTransformer accepts LazyFrame for y parameter."""
        df_dict = {
            "a": [2, 2, 2, 2, 0, 2, 2, 2, 3, 3],
            "c": ["a", "a", "a", "d", "e", "f", "g", "h", "i", "j"],
        }
        df = dataframe_init_dispatch(df_dict, library)
        df = nw.from_native(df).with_columns(nw.col("c").cast(nw.Categorical))
        df = df.to_native()

        y_lazy = pl.LazyFrame({"a": list(range(10))})

        transformer = GroupRareCategoricalLevelsTransformer(
            columns=["c"], cut_off_percent=0.2
        )

        transformer.fit(df, y_lazy)

        actual = transformer.transform(df)

        assert actual["c"].to_list() == ["a", "a", "a"] + ["rare"] * 7


class TestOtherBaseBehaviour(
    OtherBaseBehaviourTests,
    EmptyColumnsFitTransformPassTests,
):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareCategoricalLevelsTransformer"

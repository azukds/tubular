import pandas as pd
import polars as pl
import pytest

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
    assert_frame_equal_dispatch,
    dataframe_init_dispatch,
)
from tubular.nominal import GroupRareStringLevelsTransformer


class TestInit(BaseGroupRareLevelsTransformerInitTests):
    """Tests for GroupRareStringLevelsTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareStringLevelsTransformer"


class TestFit(BaseGroupRareLevelsTransformerFitTests):
    """Tests for GroupRareStringLevelsTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareStringLevelsTransformer"


class TestTransform(BaseGroupRareLevelsTransformerTransformTests):
    """Tests for GroupRareStringLevelsTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "GroupRareStringLevelsTransformer"

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    def test_handling_all_str_like_types_pandas(
        self, lazy: bool, from_json: bool
    ) -> None:
        """Test that the transformer can handle any str-like type in pandas."""
        df = pd.DataFrame(
            {
                "str": ["a", "b", "a", "a"],
                "object": ["a", "b", "a", "a"],
            },
        )
        df["str"] = df["str"].astype("string")
        transformer = GroupRareStringLevelsTransformer(
            columns=list(df.columns),
            cut_off_percent=0.3,
        )

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer = transformer.fit(df)
        transformer = _handle_from_json(transformer, from_json)

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))
        expected = df.replace("b", "rare")

        assert_frame_equal_dispatch(
            _collect_frame(df_transformed, lazy=False),
            expected,
            check_categorical=False,
        )


class TestLazyYSupport:
    """Tests for lazy y support in GroupRareStringLevelsTransformer."""

    @pytest.mark.parametrize("library", ["polars"])
    def test_lazy_y_accepted(self, library):
        """Test that GroupRareStringLevelsTransformer accepts LazyFrame for y parameter."""
        df_dict = {
            "a": [2, 2, 2, 2, 0, 2, 2, 2, 3, 3],
            "b": ["a", "a", "a", "d", "e", "f", "g", "h", "i", "j"],
        }
        df = dataframe_init_dispatch(df_dict, library)

        y_lazy = pl.LazyFrame({"a": list(range(10))})

        transformer = GroupRareStringLevelsTransformer(
            columns=["b"], cut_off_percent=0.2
        )

        transformer.fit(df, y_lazy)

        expected = dataframe_init_dispatch(
            {
                "a": [2, 2, 2, 2, 0, 2, 2, 2, 3, 3],
                "b": ["a", "a", "a"] + ["rare"] * 7,
            },
            library,
        )

        assert_frame_equal_dispatch(transformer.transform(df), expected)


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
        cls.transformer_name = "GroupRareStringLevelsTransformer"

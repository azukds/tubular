import copy

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

import tests.test_data as d
from tests.base_tests import (
    GenericFitTests,
    GenericInitTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
)
from tests.utils import (
    _check_if_skip_test,
    _collect_frame,
    _convert_to_lazy,
    _handle_from_json,
    assert_frame_equal_dispatch,
)
from tubular.mapping import BaseMappingTransformer


# The first part of this file builds out the tests for BaseMappingTransformer so that they can be
# imported into other test files (by not starting the class name with Test)
# The second part actually calls these tests (along with all other require tests) for the BaseMappingTransformer
class BaseMappingTransformerInitTests(GenericInitTests):
    """
    Tests for BaseMappingTransformer.init().
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    def test_inferred_return_dtypes(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
    ):
        "test that return_dtypes are inferred correctly if not provided"

        kwargs = minimal_attribute_dict[self.transformer_name]
        kwargs["mappings"] = {
            "a": {"a": 1, "b": 2},
            "b": {"c": True, "d": False},
            "c": {"d": 1.0, "e": 2.0},
        }
        kwargs["return_dtypes"] = None

        transformer = uninitialized_transformers[self.transformer_name](
            **kwargs,
        )

        expected = {
            "a": "Int64",
            "b": "Boolean",
            "c": "Float64",
        }

        actual = transformer.return_dtypes

        assert actual == expected, (
            f"return_dtypes attr not inferred as expected, expected {expected} but got {actual}"
        )

    @pytest.mark.parametrize(
        "mappings",
        [
            {"a": {np.nan: 1, None: 2}},
            {"a": {np.nan: 1, pd.NA: 2}},
            {"a": {None: 1, pd.NA: 2}},
        ],
    )
    def test_multiple_null_mappings_error(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
        mappings,
    ):
        "verify error thrown if multiple mappings for null are provided"

        return_dtypes = {
            "b": "Int64",
        }

        kwargs = minimal_attribute_dict[self.transformer_name]

        kwargs["mappings"] = mappings
        kwargs["return_dtypes"] = return_dtypes

        with pytest.raises(
            ValueError,
            match="Multiple mappings have been provided for null values in column a, transformer is set up to handle nan/None/NA as one",
        ):
            uninitialized_transformers[self.transformer_name](**kwargs)

    def test_mapping_to_and_from_null_error(
        self,
        uninitialized_transformers,
        minimal_attribute_dict,
    ):
        "verify error thrown if mappings are provided for both to/from null."

        return_dtypes = {
            "a": "Int64",
        }

        kwargs = minimal_attribute_dict[self.transformer_name]

        kwargs["return_dtypes"] = return_dtypes

        kwargs["mappings"]["a"][None] = "a"
        kwargs["mappings"]["a"][True] = None

        msg = (
            f"{self.transformer_name}: mappings dictionary for column a is "
            "attempting to map both to/from None, which is not accepted. "
            "If it's required to first map values to None and then to map None values, "
            "please use two MappingTransformer steps."
        )

        with pytest.raises(
            ValueError,
            match=msg,
        ):
            uninitialized_transformers[self.transformer_name](**kwargs)


class BaseMappingTransformerTransformTests(GenericTransformTests):
    """
    Tests for the transform method on MappingTransformer.
    Note this deliberately avoids starting with "Tests" so that the tests are not run on import.
    """

    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas", "polars"],
        indirect=True,
    )
    def test_mappings_unchanged(
        self,
        minimal_attribute_dict,
        uninitialized_transformers,
        minimal_dataframe_lookup,
        from_json,
        lazy,
    ):
        """Test that mappings is unchanged in transform."""
        df = minimal_dataframe_lookup[self.transformer_name]

        args = minimal_attribute_dict[self.transformer_name].copy()

        transformer = uninitialized_transformers[self.transformer_name](**args)

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        transformer = _handle_from_json(transformer, from_json)

        transformer.transform(_convert_to_lazy(df, lazy=lazy))

        mapping = args["mappings"]
        assert mapping == transformer.mappings, (
            f"{self.transformer_name}.transform has changed self.mappings unexpectedly, expected {mapping} but got {transformer.mappings}"
        )

    @pytest.mark.parametrize(
        "minimal_dataframe_lookup",
        ["pandas"],
        indirect=True,
    )
    def test_pandas_index_not_updated(
        self,
        initialized_transformers,
        minimal_dataframe_lookup,
    ):
        """Test that the original (pandas) dataframe index is not transformed when transform method used."""

        df = minimal_dataframe_lookup[self.transformer_name]

        transformer = initialized_transformers[self.transformer_name]

        # update to abnormal index
        df.index = [2 * i for i in df.index]

        original_df = copy.deepcopy(df)

        transformer = transformer.fit(df, df["a"])

        _ = transformer.transform(df)

        assert_frame_equal_dispatch(df, original_df)


class TestInit(BaseMappingTransformerInitTests):
    """Tests for BaseMappingTransformer.init()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseMappingTransformer"


class TestFit(GenericFitTests):
    """Generic tests for transformer.fit()"""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseMappingTransformer"


class TestTransform(BaseMappingTransformerTransformTests):
    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseMappingTransformer"

    @pytest.mark.parametrize("library", ["pandas", "polars"])
    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("from_json", [True, False])
    def test_X_returned(self, lazy, from_json, library):
        """Test that X is returned from transform."""

        df = d.create_df_1(library=library)

        mapping = {
            "a": {1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f"},
            "b": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6},
        }

        transformer = BaseMappingTransformer(mappings=mapping)

        if _check_if_skip_test(transformer, df, lazy=lazy, from_json=from_json):
            return

        expected = nw.from_native(df).clone().to_native()

        df_transformed = transformer.transform(_convert_to_lazy(df, lazy=lazy))

        assert_frame_equal_dispatch(_collect_frame(df_transformed, lazy=lazy), expected)

        # Check outcomes for single rows
        df = nw.from_native(df)
        expected = nw.from_native(expected)
        for i in range(len(df)):
            df_transformed_row = transformer.transform(
                _convert_to_lazy(df[[i]].to_native(), lazy=lazy)
            )
            df_expected_row = expected[[i]].to_native()

            assert_frame_equal_dispatch(
                _collect_frame(df_transformed_row, lazy=lazy),
                df_expected_row,
            )


class TestOtherBaseBehaviour(OtherBaseBehaviourTests):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "BaseMappingTransformer"

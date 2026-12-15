from tests.base_tests import (
    EmptyCappingsFitTransformPassTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
)
from tests.capping.test_BaseCappingTransformer import (
    CappingLazyYSupportTests,
    GenericCappingFitTests,
    GenericCappingInitTests,
    GenericCappingTransformTests,
    NullOutputMixin,
    ValueCappingInitTests,
)


class TestInit(GenericCappingInitTests, ValueCappingInitTests):
    """Tests for ValueOutOfRangeNullTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueOutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestFit(GenericCappingFitTests):
    """Tests for ValueOutOfRangeNullTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueOutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestTransform(
    NullOutputMixin,
    GenericCappingTransformTests,
    GenericTransformTests,
):
    """Tests for ValueOutOfRangeNullTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueOutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestLazyYSupport(CappingLazyYSupportTests):
    """Tests for lazy y support in ValueOutOfRangeNullTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueOutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestOtherBaseBehaviour(
    OtherBaseBehaviourTests,
    EmptyCappingsFitTransformPassTests,
):
    """
    Class to run tests for BaseTransformerBehaviour outside the three standard methods.

    May need to overwrite specific tests in this class if the tested transformer modifies this behaviour.
    """

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueOutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"

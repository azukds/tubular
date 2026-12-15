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
)


class TestInit(GenericCappingInitTests):
    """Tests for OutOfRangeNullTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "OutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestFit(GenericCappingFitTests):
    """Tests for OutOfRangeNullTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "OutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestTransform(
    NullOutputMixin, GenericCappingTransformTests, GenericTransformTests
):
    """Tests for OutOfRangeNullTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "OutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"


class TestLazyYSupport(CappingLazyYSupportTests):
    """Tests for lazy y support in OutOfRangeNullTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "OutOfRangeNullTransformer"
        cls.cap_arg = "quantiles"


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
        cls.transformer_name = "OutOfRangeNullTransformer"
        cls.cap_arg = "capping_values"

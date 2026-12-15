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
    QuantileCappingFitTests,
    QuantileCappingInitTests,
    QuantileCappingTransformTests,
)


class TestInit(GenericCappingInitTests, QuantileCappingInitTests):
    """Tests for QuantileOutOfRangeNullTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileOutOfRangeNullTransformer"
        cls.cap_arg = "quantiles"


class TestFit(GenericCappingFitTests, QuantileCappingFitTests):
    """Tests for QuantileOutOfRangeNullTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileOutOfRangeNullTransformer"
        cls.cap_arg = "quantiles"


class TestTransform(
    NullOutputMixin,
    QuantileCappingTransformTests,
    GenericCappingTransformTests,
    GenericTransformTests,
):
    """Tests for QuantileOutOfRangeNullTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileOutOfRangeNullTransformer"
        cls.cap_arg = "quantiles"


class TestLazyYSupport(CappingLazyYSupportTests):
    """Tests for lazy y support in QuantileOutOfRangeNullTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileOutOfRangeNullTransformer"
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
        cls.transformer_name = "QuantileOutOfRangeNullTransformer"
        cls.cap_arg = "quantiles"

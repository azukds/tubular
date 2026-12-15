from tests.base_tests import (
    EmptyCappingsFitTransformPassTests,
    GenericTransformTests,
    OtherBaseBehaviourTests,
)
from tests.capping.test_BaseCappingTransformer import (
    CappingLazyYSupportTests,
    ClipOutputMixin,
    GenericCappingFitTests,
    GenericCappingInitTests,
    GenericCappingTransformTests,
    QuantileCappingFitTests,
    QuantileCappingInitTests,
    QuantileCappingTransformTests,
)


class TestInit(GenericCappingInitTests, QuantileCappingInitTests):
    """Tests for QuantileCappingTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileCappingTransformer"
        cls.cap_arg = "quantiles"


class TestFit(GenericCappingFitTests, QuantileCappingFitTests):
    """Tests for QuantileCappingTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileCappingTransformer"
        cls.cap_arg = "quantiles"


class TestTransform(
    ClipOutputMixin,
    QuantileCappingTransformTests,
    GenericCappingTransformTests,
    GenericTransformTests,
):
    """Tests for QuantileCappingTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileCappingTransformer"
        cls.cap_arg = "quantiles"


class TestLazyYSupport(CappingLazyYSupportTests):
    """Tests for lazy y support in QuantileCappingTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "QuantileCappingTransformer"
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
        cls.transformer_name = "QuantileCappingTransformer"
        cls.cap_arg = "quantiles"

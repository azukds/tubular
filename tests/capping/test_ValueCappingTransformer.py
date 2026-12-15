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
    ValueCappingInitTests,
)


class TestInit(GenericCappingInitTests, ValueCappingInitTests):
    """Tests for ValueCappingTransformer.init()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueCappingTransformer"
        cls.cap_arg = "capping_values"


class TestFit(GenericCappingFitTests):
    """Tests for ValueCappingTransformer.fit()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueCappingTransformer"
        cls.cap_arg = "capping_values"


class TestTransform(
    ClipOutputMixin,
    GenericCappingTransformTests,
    GenericTransformTests,
):
    """Tests for ValueCappingTransformer.transform()."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueCappingTransformer"
        cls.cap_arg = "capping_values"


class TestLazyYSupport(CappingLazyYSupportTests):
    """Tests for lazy y support in ValueCappingTransformer."""

    @classmethod
    def setup_class(cls):
        cls.transformer_name = "ValueCappingTransformer"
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
        cls.transformer_name = "ValueCappingTransformer"
        cls.cap_arg = "capping_values"

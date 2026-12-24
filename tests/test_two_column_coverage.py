"""Meta-test ensuring every transformer is either covered by the two column select tests or explicitly opted out."""

from tests.conftest import TWO_COLUMN_OPT_OUTS
from tubular.base import CLASS_REGISTRY


def test_every_transformer_has_two_column_config_or_opt_out(two_column_attribute_dict):
    all_names = set(CLASS_REGISTRY)
    configured = set(two_column_attribute_dict)

    assert not configured & set(TWO_COLUMN_OPT_OUTS), (
        f"transformers both configured and opted out: {configured & set(TWO_COLUMN_OPT_OUTS)}"
    )
    assert not (configured | set(TWO_COLUMN_OPT_OUTS)) - all_names, (
        "unknown transformer names in two column config/opt outs"
    )
    missing = all_names - configured - set(TWO_COLUMN_OPT_OUTS)
    assert not missing, (
        f"add to two_column_attribute_dict (and two_column_dataframe_lookup) or TWO_COLUMN_OPT_OUTS: {sorted(missing)}"
    )

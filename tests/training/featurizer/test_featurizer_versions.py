"""`featurizer_versions` is the one answer to "which featurizer generation is this".

The pre-v8 properties are fixed history: they must stay true of v5/v7 and false of
v8 whatever the live version is, so they are pinned by literal version, not
relative to the live one.
"""

import pytest

from tichu_training import featurizer, featurizer_v5_frozen, featurizer_v7_frozen
from tichu_training import featurizer_versions as fv


def test_each_version_resolves_to_its_own_module_and_width():
    assert fv.featurizer_module("v5") is featurizer_v5_frozen
    assert fv.featurizer_module("v7") is featurizer_v7_frozen
    assert fv.featurizer_module("v8") is featurizer
    assert (fv.output_dim("v5"), fv.output_dim("v7"), fv.output_dim("v8")) == (224, 824, 797)


def test_a_version_with_no_module_fails_by_name():
    with pytest.raises(fv.UnknownFeaturizerVersion, match="v6"):
        fv.featurizer_module("v6")


def test_pre_v8_properties_belong_to_v5_and_v7_only():
    for version in ("v5", "v7"):
        assert fv.trained_on_round_local_scores(version)
        assert fv.pins_grand_seat_to_act(version)
        assert not fv.is_live(version)
    assert not fv.trained_on_round_local_scores("v8")
    assert not fv.pins_grand_seat_to_act("v8")
    # A future generation is not "pre-v8" just because it is not the live one.
    assert not fv.trained_on_round_local_scores("v9")
    assert fv.is_live("v8")


def test_only_v7_is_a_net_widening_target():
    assert fv.is_additive("v7")
    assert not fv.is_additive("v8")

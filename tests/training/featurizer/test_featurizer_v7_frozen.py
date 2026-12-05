"""The FROZEN v7 featurizer reproduces the v7 Feature Vector after the v8 bump.

ADR-0046 point 9: v8 is non-additive, so older Checkpoints play only in the gate
and eval, through a frozen v7 featurizer injected into `MLAgent`. These tests pin
the v7 contract (version, 824 dims) and byte-identity against a golden captured
from the live v7 `featurize` just before v8 replaced it.
"""

from pathlib import Path

import numpy as np

from tichu_training import featurizer_v7_frozen as fz7

from .v6_golden_states import golden_states as v6_golden_states
from .v7_golden_states import golden_states

_V7_GOLDEN = Path(__file__).parent / "fixtures" / "v7_golden.npz"
_V6_GOLDEN = Path(__file__).parent / "fixtures" / "v6_golden.npz"


def test_version_and_dim_are_the_v7_contract():
    assert fz7.FEATURIZER_VERSION == "v7"
    assert fz7.FEATURIZER_OUTPUT_DIM == 824


def test_frozen_v7_matches_the_v7_golden():
    with np.load(_V7_GOLDEN) as z:
        golden = z["vectors"]
    states = golden_states()
    assert golden.shape == (len(states), 824)
    for i, state in enumerate(states):
        vec = fz7.featurize(state)
        assert vec.dtype == np.float32
        np.testing.assert_array_equal(vec, golden[i], err_msg=f"golden state {i}")


def test_frozen_v7_keeps_the_v6_prefix():
    """The ADR-0044 additive invariant, now pinned on the frozen module: a v7
    vector's first 591 dims are the v6 vector. It ends at v8 (ADR-0046)."""
    with np.load(_V6_GOLDEN) as z:
        golden = z["vectors"]
    for i, state in enumerate(v6_golden_states()):
        np.testing.assert_array_equal(fz7.featurize(state)[:591], golden[i])

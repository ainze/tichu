"""The co-train rollout on the Rust engine (ADR-0050 phase 4) records what the
Python rollout records: same step kinds, shapes and masks, legal choices, and a
reward per Round. Distribution checks against the Python rollout run separately
(they need thousands of Rounds)."""
import pytest
import torch

import tichu_rust

try:
    tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from tichu_eval.full_position_pool import generate_full_position_pool  # noqa: E402
from tichu_training.awr.value_baseline import ValueBaseline  # noqa: E402
from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork  # noqa: E402
from tichu_training.bc.heads import BCModel  # noqa: E402
from tichu_training.bc.schupfen_model import SchupfenNetwork  # noqa: E402
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM  # noqa: E402
from tichu_training.perfect_info import PERFECT_INFO_DIM, featurize_perfect_info  # noqa: E402
from tichu_training.ppo.cotrain import BatchedCoTrainPolicy  # noqa: E402
from tichu_training.ppo.rollout import collect_rollout  # noqa: E402
from tichu_training.ppo.rust_rollout import _critic_input, collect_rollout_rust  # noqa: E402


def _policy(seed=0):
    torch.manual_seed(seed)
    d = FEATURIZER_OUTPUT_DIM
    return BatchedCoTrainPolicy(
        BCModel(d, skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16,
                head_hidden=16, use_legal_mask=True),
        SchupfenNetwork(d, skill_dim=8, hidden=16),
        TichuCallNetwork(d, skill_dim=8, hidden=16),
        GrandTichuCallNetwork(d, skill_dim=8, hidden=16),
        ValueBaseline(PERFECT_INFO_DIM, hidden=16),
        skill_decile=9, perfect_info=True, generator=torch.Generator().manual_seed(1),
        train_wish=True, train_dragon=True,
    )


def test_steps_have_the_python_rollouts_shape():
    pos = generate_full_position_pool(seed=5, n=24)
    rust = collect_rollout_rust(pos, _policy(), learner_team=1)
    py = collect_rollout(pos, _policy(), learner_team=1)
    assert len(rust) == len(py) == 48
    kinds = {s.decision_type for t in rust for s in t.steps}
    assert {"grand", "schupfen", "play"} <= kinds
    for t_r in rust:
        assert t_r.team == 1 and t_r.seat in (1, 3)
        for s in t_r.steps:
            assert s.features.shape == (FEATURIZER_OUTPUT_DIM,)
            assert s.critic_features.shape == (PERFECT_INFO_DIM,)
            assert s.logprob <= 0
            if s.decision_type == "play":
                assert s.legal_mask.dtype == torch.bool and bool(s.legal_mask[s.intent_index])
            elif s.decision_type == "schupfen":
                assert s.legal_mask.sum() == 14 and all(s.legal_mask[int(i)] for i in s.intent_index)
            else:
                assert s.legal_mask is None
    # Zero-sum within a seat-swapped pair is not given; each Round's reward is shared
    # by its two learner seats.
    for a, b in zip(rust[::2], rust[1::2]):
        assert a.reward == b.reward


def test_the_critic_grid_is_featurize_perfect_info():
    from tichu_engine.card_slots import card_slot
    pos = generate_full_position_pool(seed=9, n=1)[0]
    gs, seat = pos.state, 2
    from tichu_training.featurizer import featurize
    obs = featurize(gs.private_view(seat))
    hands = [[sum(1 << card_slot(c) for c in h) for h in gs.hands]]
    import numpy as np
    got = _critic_input(torch.from_numpy(obs[None]), np.array(hands, dtype=np.uint64),
                        np.array([seat]))
    assert torch.equal(got[0], torch.from_numpy(featurize_perfect_info(gs, seat)))

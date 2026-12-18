"""The co-train rollout on the Rust engine (ADR-0050): step kinds, shapes and masks,
legal choices, and a reward per Round equal to the Table's score margin."""
import numpy as np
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
from tichu_training.perfect_info import PERFECT_INFO_DIM  # noqa: E402
from tichu_training.ppo.cotrain import BatchedCoTrainPolicy  # noqa: E402
from tichu_training.ppo.rust_rollout import collect_rollout_rust  # noqa: E402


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
    )


def test_steps_have_the_rollout_shape():
    pos = generate_full_position_pool(seed=5, n=24)
    rust = collect_rollout_rust(pos, _policy(), learner_team=1)
    assert len(rust) == 48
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
    # Each Round's reward is shared by its two learner seats.
    for a, b in zip(rust[::2], rust[1::2]):
        assert a.reward == b.reward


def test_the_critic_grid_holds_next_partner_previous_hands():
    from tichu_training.ppo.rust_rollout import _critic_input
    feats = torch.zeros(2, FEATURIZER_OUTPUT_DIM)
    hands = np.array([[1 << 0, 1 << 1, 1 << 2, 1 << 3]] * 2, dtype=np.uint64)
    got = _critic_input(feats, hands, np.array([0, 2]))
    assert got.shape == (2, PERFECT_INFO_DIM)
    grid = got[:, FEATURIZER_OUTPUT_DIM:].reshape(2, 3, 56)
    # seat 0 sees seats 1, 2, 3; seat 2 sees seats 3, 0, 1.
    assert [int(grid[0, k].nonzero()) for k in range(3)] == [1, 2, 3]
    assert [int(grid[1, k].nonzero()) for k in range(3)] == [3, 0, 1]


def _rewards_match_the_table(pol, team, seed, n):
    pos = generate_full_position_pool(seed=seed, n=n)
    keep = []
    trajs = collect_rollout_rust(pos, pol, opponent_policy=_policy(7), learner_team=team,
                                 keep_table=keep)
    out = keep[0].outcomes()
    for k, t in enumerate(trajs):
        i = k // 2
        assert t.reward == out[i, team] - out[i, 1 - team]
    return {s.decision_type for t in trajs for s in t.steps}


@pytest.mark.parametrize("team", [0, 1])
def test_every_decision_kind_is_recorded_and_rewarded(team):
    kinds = _rewards_match_the_table(_policy(team), team, seed=40 + team, n=150)
    assert kinds == {"grand", "schupfen", "tichu", "play", "wish", "dragon"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_nets_on_the_gpu_sample_there():
    from tichu_training.ppo.on_device import OnDevice
    pol = _policy(3)
    for name in ("play_model", "schupfen_model", "critic"):
        setattr(pol, name, OnDevice(getattr(pol, name), "cuda"))
    pol.call_models = {k: OnDevice(m, "cuda") for k, m in pol.call_models.items()}
    _rewards_match_the_table(pol, 0, seed=77, n=60)

"""A v7 agent's Grand Tichu inputs are what v7 was trained and evaluated on.

Before v8 every caller pinned `current_player=0` at the Grand Tichu decision, so
v7 Grand Tichu nets only ever saw seat 0 to act there. v8 dropped the pin (the
Seat To Act is "me", ADR-0046 point 2), so `play_full_round` now hands the asked
seat. A v7 gate opponent must keep seeing the pinned input — on the frozen-v7
path only — and its scores stay round-local. A v8 agent feeds the view as is.
"""

from dataclasses import replace

import numpy as np
import torch

from tichu_engine.state import GameState, PublicState, Trick
from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_inference.ml_agent import MLAgent
from tichu_training import featurizer as fz_v8
from tichu_training import featurizer_v7_frozen as fz_v7


class _Recorder:
    """A stand-in call net: records each feature vector, always declines."""

    def __init__(self):
        self.seen = []

    def __call__(self, features, skill):
        self.seen.append(features[0].numpy().copy())
        return torch.tensor([[1.0, 0.0]])


def _grand_view(seat: int):
    """The Grand Tichu state `play_full_round` hands `seat` at v8: the asked seat
    to act, plus game-cumulative scores as the live /act request carries them."""
    prefixes = generate_full_position_pool(seed=4, n=1)[0].grand_prefixes
    hands = tuple(frozenset(p) for p in prefixes)
    public = PublicState(
        current_player=seat, hand_sizes=tuple(len(h) for h in hands),
        scores=(350, 150), trick=Trick.empty(),
    )
    return GameState(hands=hands, public=public).private_view(seat)


def _agent(featurizer):
    rec = _Recorder()
    agent = MLAgent.from_loaded(lambda *a: None, grand_call=rec, featurizer=featurizer)
    return agent, rec


def test_a_v7_agent_sees_the_pinned_seat_and_round_local_scores_at_grand():
    view = _grand_view(seat=2)
    agent, rec = _agent(fz_v7)

    assert agent.should_call(view, "grand") is False
    # What the pre-v8 code fed the v7 grand net: current_player pinned to 0, and
    # the round-local team score (zero at deal time).
    pinned = replace(view, public=replace(view.public, current_player=0, scores=(0, 0)))
    assert len(rec.seen) == 1
    assert np.array_equal(rec.seen[0], fz_v7.featurize(pinned))
    assert not np.array_equal(rec.seen[0], fz_v7.featurize(
        replace(view, public=replace(view.public, scores=(0, 0))))), \
        "the test state must actually differ from the pinned one"


def test_a_v8_agent_keeps_the_asked_seat_to_act_at_grand():
    view = _grand_view(seat=2)
    agent, rec = _agent(fz_v8)

    agent.should_call(view, "grand")

    # v8 feeds the view unchanged: the asked seat to act and the view's scores
    # (round-start game score, ADR-0046) — no pin, no round-local rewrite.
    assert np.array_equal(rec.seen[0], fz_v8.featurize(view))

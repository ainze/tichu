"""Serving pins the Seat To Act at non-Play Decisions (review note 2026-12-05, S6).

Every training path featurizes Schupfen, Mahjong-Wish and Dragon-give rows (and,
from v8, Grand Tichu rows) with `current_player` = the deciding seat: the engine
puts the turn there, and the BC emitters copy it. Serving used to feed whatever
`current_player` the client sent, the same shape as the old Schupfen skew
(a3438f9). The agent now sets it itself, so a client that sends another seat
cannot move the input.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from tichu_engine.cards import Card, Suit
from tichu_engine.state import (
    DragonGivePending, GameState, MahjongWishPending, PublicState, SchupfenPending, Trick,
)
from tichu_inference.ml_agent import MLAgent
from tichu_training import featurizer as fz_v8
from tichu_training.bc.heads import HEAD_LOGIT_DIMS
from tichu_training.card_slots import CARD_SLOTS

SEAT = 2
WRONG = 3


class _PolicyRecorder:
    def __init__(self):
        self.seen = []

    def __call__(self, features, skill, *mask):
        self.seen.append(features[0].numpy().copy())
        return {k: torch.zeros(1, d) for k, d in HEAD_LOGIT_DIMS.items()}


class _SchupfenRecorder:
    def __init__(self):
        self.seen = []

    def __call__(self, features, skill):
        self.seen.append(features[0].numpy().copy())
        return tuple(torch.zeros(1, CARD_SLOTS) for _ in range(3))


class _CallRecorder:
    def __init__(self):
        self.seen = []

    def __call__(self, features, skill):
        self.seen.append(features[0].numpy().copy())
        return torch.tensor([[1.0, 0.0]])


def _view(pending, current_player=WRONG):
    hands = tuple(
        frozenset(Card(suit, 2 + 3 * seat + k) for suit in Suit for k in range(3))
        for seat in range(4)
    )
    public = PublicState(
        current_player=current_player, hand_sizes=tuple(len(h) for h in hands),
        scores=(0, 0), trick=Trick.empty(), pending_decision=pending,
    )
    return GameState(hands=hands, public=public).private_view(SEAT)


def _as_trained(view):
    return replace(view, public=replace(view.public, current_player=SEAT))


@pytest.mark.parametrize("pending", [
    MahjongWishPending(player=SEAT),
    DragonGivePending(winner=SEAT, points=10),
], ids=["wish", "dragon"])
def test_wish_and_dragon_are_featurized_with_the_deciding_seat_to_act(pending):
    rec = _PolicyRecorder()
    agent = MLAgent.from_loaded(rec, featurizer=fz_v8)
    view = _view(pending)
    agent.act(view)
    assert not agent.last_fallback_used
    assert np.array_equal(rec.seen[-1], fz_v8.featurize(_as_trained(view)))
    assert not np.array_equal(rec.seen[-1], fz_v8.featurize(view)), \
        "the test must send a current_player that changes the features"


def test_schupfen_is_featurized_with_the_deciding_seat_to_act():
    rec = _SchupfenRecorder()
    agent = MLAgent.from_loaded(_PolicyRecorder(), schupfen=rec, featurizer=fz_v8)
    view = _view(SchupfenPending(submitted=(None, None, None, None)), current_player=0)
    agent.act(view)
    assert not agent.last_fallback_used
    assert np.array_equal(rec.seen[-1], fz_v8.featurize(_as_trained(view)))


def test_a_v8_grand_call_is_featurized_with_the_asked_seat_to_act():
    rec = _CallRecorder()
    agent = MLAgent.from_loaded(_PolicyRecorder(), grand_call=rec, featurizer=fz_v8)
    view = _view(None, current_player=0)
    agent.should_call(view, "grand")
    assert np.array_equal(rec.seen[-1], fz_v8.featurize(_as_trained(view)))

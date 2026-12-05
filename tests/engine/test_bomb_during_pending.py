"""Regression (review note 2026-12-05, E6): no bomb while a decision is owed.

`step` validated a `BombInterrupt` only through `legal_bomb_interrupts`, which
ignored `pending_decision`. A bomb stepped during a pending Dragon give or Mahjong
wish would overwrite that decision (the give or wish was lost). The Bomb Window
contract (ADR-0045) never opens a window while one is pending; the engine now
enforces it too.
"""

import pytest

from tichu_engine.cards import Card, Suit
from tichu_engine.combinations import FourOfAKindBomb, Single
from tichu_engine.engine import step
from tichu_engine.legality import BombInterrupt, legal_bomb_interrupts
from tichu_engine.state import (
    DragonGivePending, GameState, MahjongWishPending, PublicState, Trick,
)

_BOMB = tuple(Card(suit=s, rank=7) for s in Suit)


def _with_pending(pending) -> GameState:
    hands = (
        frozenset({Card(Suit.JADE, 2), Card(Suit.JADE, 3)}),
        frozenset({Card(Suit.JADE, 4)}),
        frozenset({Card(Suit.JADE, 5)}),
        frozenset(_BOMB) | {Card(Suit.JADE, 9)},
    )
    trick = Trick.empty().add_play(player=0, combination=Single(Card(Suit.JADE, 2)))
    return GameState(hands=hands, public=PublicState(
        current_player=0, hand_sizes=tuple(len(h) for h in hands), scores=(0, 0),
        trick=trick, pending_decision=pending))


@pytest.mark.parametrize("pending", [
    MahjongWishPending(player=0),
    DragonGivePending(winner=0, points=10),
])
def test_no_bomb_interrupt_while_a_decision_is_pending(pending):
    state = _with_pending(pending)
    assert legal_bomb_interrupts(state, 3) == frozenset()
    with pytest.raises(ValueError):
        step(state, BombInterrupt(player=3, bomb=FourOfAKindBomb(*_BOMB)))


def test_the_same_bomb_is_legal_once_nothing_is_pending():
    state = _with_pending(None)
    assert FourOfAKindBomb(*_BOMB) in legal_bomb_interrupts(state, 3)

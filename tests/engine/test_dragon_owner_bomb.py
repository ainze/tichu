"""The Dragon's owner may bomb its own Dragon at the closing Pass (ADR-0048).

A trick won by a single Dragon is given to an opponent. The owner can keep the
points by bombing its own Dragon before the trick closes: the bomb is then the
top, so the trick goes to the bomber's team like any bombed trick. ADR-0047
left the owner out of the closing-Pass Bomb Window because the owner wins the
trick anyway; for a Dragon trick winning means giving it away, so the owner is
asked there, and asked first.

The owner is `current_player` in the closing state, so every "am I out of
turn?" check goes through `is_bomb_window_seat` instead of comparing seats.
"""

from dataclasses import replace

from tichu_engine.bomb_windows import BombWindows
from tichu_engine.cards import DRAGON, Card, Suit
from tichu_engine.combinations import FourOfAKindBomb, Single
from tichu_engine.engine import final_pass_window, step
from tichu_engine.legality import (
    PASS,
    BombInterrupt,
    is_bomb_window_seat,
    legal_actions_for,
    legal_bomb_interrupts,
)
from tichu_engine.state import DragonGivePending, GameState, PublicState, Trick


def _c(suit: Suit, rank: int) -> Card:
    return Card(suit=suit, rank=rank)


def _bomb(rank: int) -> frozenset:
    return frozenset(_c(s, rank) for s in (Suit.JADE, Suit.SWORD, Suit.PAGODA, Suit.STAR))


def _filler(*ranks: int) -> frozenset:
    return frozenset(_c(Suit.JADE, r) for r in ranks)


_DRAGON = Single(DRAGON)
_TEN = Single(_c(Suit.SWORD, 10))


def _before_closing_pass(lead=_DRAGON, extra=None):
    """Seat 0 leads `lead`; seats 1 and 2 pass; seat 3 is about to pass, which
    closes the trick. Seats 0 (the owner), 2 and 3 hold bombs; seat 1 does not."""
    hands = {
        0: frozenset({lead.card}) | _bomb(2) | _filler(14),
        1: _filler(3, 4),
        2: _bomb(5) | _filler(6),
        3: _bomb(7) | _filler(8),
    }
    if extra:
        hands.update(extra)
    full = tuple(hands.get(p, frozenset()) for p in range(4))
    state = GameState(hands=full, public=PublicState(
        current_player=0,
        hand_sizes=tuple(len(h) for h in full),  # type: ignore[arg-type]
        scores=(0, 0),
        trick=Trick.empty(),
    ))
    for a in (lead, PASS, PASS):
        state, _, _, _ = step(state, a)
    assert state.public.current_player == 3
    return state


def _owner_bomb(closing: GameState) -> BombInterrupt:
    (bomb,) = legal_bomb_interrupts(closing, 0)
    return BombInterrupt(player=0, bomb=bomb)


def test_the_dragon_owner_is_asked_first_at_the_closing_pass():
    closing, queue = final_pass_window(_before_closing_pass())
    assert closing.public.current_player == 0
    assert queue == (0, 2, 3)


def test_the_owner_of_any_other_trick_is_still_not_asked():
    _, queue = final_pass_window(_before_closing_pass(lead=_TEN))
    assert queue == (2, 3)


def test_the_dragon_owner_alone_with_a_bomb_still_opens_a_window():
    state = _before_closing_pass(extra={2: _filler(5, 6), 3: _filler(7, 8)})
    _, queue = final_pass_window(state)
    assert queue == (0,)


def test_bombing_your_own_dragon_keeps_the_trick_and_skips_the_gift():
    closing, _ = final_pass_window(_before_closing_pass())
    assert legal_bomb_interrupts(closing, 0)
    state, _, _, _ = step(closing, _owner_bomb(closing))
    pub = state.public
    assert pub.pending_decision is None
    assert pub.trick.leader == 0 and pub.trick.passes == frozenset()
    assert pub.current_player == 1                    # everyone may answer the bomb
    for _ in range(3):                                # 1, 2, 3 pass
        state, _, _, info = step(state, PASS)
    assert info["trick_winner"] == 0
    assert info["trick_points"] == 25                 # the Dragon's 25 stays home
    assert state.public.pending_decision is None      # no Dragon give
    assert state.public.scores == (25, 0)
    assert state.public.current_player == 0


def test_an_opponent_may_still_overbomb_the_owner():
    closing, _ = final_pass_window(_before_closing_pass())
    state, _, _, _ = step(closing, _owner_bomb(closing))
    assert 3 in {s for s in range(4) if legal_bomb_interrupts(state, s)}
    state, _, _, _ = step(state, PASS)                 # seat 1
    state, _, _, _ = step(state, PASS)                 # seat 2
    assert legal_bomb_interrupts(state, 3) == frozenset()  # 3 is on turn: a Play
    (bomb,) = (a for a in legal_actions_for(state.private_view(3))
               if isinstance(a, FourOfAKindBomb))
    state, _, _, _ = step(state, bomb)
    assert state.public.trick.leader == 3


def test_the_owner_sees_an_out_of_turn_offer_not_an_on_turn_play():
    """Pass plus BombInterrupts, as any Bomb Window seat sees. An on-turn legal
    set would offer bare bombs and, under a wish a bomb fulfils, no Pass."""
    closing, _ = final_pass_window(_before_closing_pass())
    closing = replace(closing, public=replace(closing.public, mahjong_wish=2))
    legal = legal_actions_for(closing.private_view(0))
    assert legal == frozenset({PASS, _owner_bomb(closing)})


def test_is_bomb_window_seat():
    closing, _ = final_pass_window(_before_closing_pass())
    pub = closing.public
    assert is_bomb_window_seat(pub, 0)                # the Dragon owner, on turn
    assert is_bomb_window_seat(pub, 2)                # any other seat
    ten_closing, _ = final_pass_window(_before_closing_pass(lead=_TEN))
    assert not is_bomb_window_seat(ten_closing.public, 0)
    mid = _before_closing_pass()                       # seat 3 on turn, trick open
    assert not is_bomb_window_seat(mid.public, 3)
    assert is_bomb_window_seat(mid.public, 0)


def test_bomb_windows_owner_bomb_replaces_the_pass():
    state = _before_closing_pass()
    win = BombWindows()
    state, done, _ = win.apply(state, PASS, actor=3, in_window=False)
    assert win.queue == [0, 2, 3]
    actor, in_window = win.next_actor(state)
    assert (actor, in_window) == (0, True)
    state, done, _ = win.apply(state, _owner_bomb(state), actor=0, in_window=True)
    assert not done
    assert state.public.trick.leader == 0
    assert state.public.pending_decision is None


def test_bomb_windows_all_declining_still_gives_the_dragon():
    state = _before_closing_pass()
    expected, _, _, _ = step(state, PASS)
    assert isinstance(expected.public.pending_decision, DragonGivePending)
    win = BombWindows()
    state, _, _ = win.apply(state, PASS, actor=3, in_window=False)
    for _ in range(3):
        actor, in_window = win.next_actor(state)
        state, _, _ = win.apply(state, PASS, actor=actor, in_window=True)
    assert state == expected


def test_the_owners_play_mask_is_bombs_only_like_every_window_seat():
    from tichu_training.action_space import legal_mask, play_intent_index

    closing, _ = final_pass_window(_before_closing_pass())
    mask = legal_mask("play", closing, 0)
    assert not mask[play_intent_index(PASS)]
    assert mask[play_intent_index(_owner_bomb(closing))]
    assert int(mask.sum()) == 1

"""Final-pass Bomb Window (review note 2026-12-05, E1; ADR-0047).

Rulebook FAQ: "When 3 players pass in turn order, any player may bomb before the
trick is considered over." The engine resolves a trick inside `step` on the
closing Pass, so a driver that wants to offer this moment asks
`final_pass_window(state)` BEFORE stepping a Pass: it returns the *closing
state* (the Pass recorded, the trick still open, the turn back with the trick's
owner) and the seats to ask. `BombWindows` is the one driver helper that runs
these windows and the ADR-0045 after-Play windows for every round driver.
"""

from dataclasses import replace

from tichu_engine.bomb_windows import BombWindows
from tichu_engine.cards import DRAGON, Card, Suit
from tichu_engine.combinations import Single
from tichu_engine.engine import final_pass_window, step
from tichu_engine.legality import PASS, BombInterrupt, legal_bomb_interrupts
from tichu_engine.state import DragonGivePending, GameState, PublicState, Trick


def _c(suit: Suit, rank: int) -> Card:
    return Card(suit=suit, rank=rank)


def _bomb(rank: int) -> frozenset:
    return frozenset(_c(s, rank) for s in (Suit.JADE, Suit.SWORD, Suit.PAGODA, Suit.STAR))


def _filler(*ranks: int) -> frozenset:
    return frozenset(_c(Suit.JADE, r) for r in ranks)


def _leading(hands: dict[int, frozenset], current_player: int = 0) -> GameState:
    full = tuple(hands.get(p, frozenset()) for p in range(4))
    public = PublicState(
        current_player=current_player,
        hand_sizes=tuple(len(h) for h in full),  # type: ignore[arg-type]
        scores=(0, 0),
        trick=Trick.empty(),
    )
    return GameState(hands=full, public=public)


_TEN = Single(_c(Suit.SWORD, 10))


def _before_closing_pass(lead=_TEN, extra=None):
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
    state = _leading(hands)
    for a in (lead, PASS, PASS):
        state, _, _, _ = step(state, a)
    assert state.public.current_player == 3
    return state


def test_the_closing_pass_opens_a_window_on_the_still_open_trick():
    state = _before_closing_pass()
    closing, queue = final_pass_window(state)
    pub = closing.public
    assert pub.trick.top_combination == _TEN            # not resolved yet
    assert pub.trick.passes == frozenset({1, 2, 3})     # the closing Pass is recorded
    assert pub.current_player == 0                      # the turn is back with the owner
    assert pub.pass_stats_by_player[3][0] == state.public.pass_stats_by_player[3][0] + 1
    # Asked in turn order from the passer's left; the owner is not asked (it
    # would win the trick and could lead the bomb), the final passer is.
    assert queue == (2, 3)


def test_no_window_when_the_pass_does_not_close_the_trick():
    state = _leading({
        0: frozenset({_TEN.card}) | _filler(14),
        1: _filler(3, 4),
        2: _bomb(5) | _filler(6),
        3: _bomb(7) | _filler(8),
    })
    state, _, _, _ = step(state, _TEN)         # seat 1 to act; its Pass leaves 2 and 3
    assert final_pass_window(state) is None


def test_no_window_when_nobody_but_the_owner_holds_a_bomb():
    state = _before_closing_pass(extra={2: _filler(5, 6), 3: _filler(7, 8)})
    assert final_pass_window(state) is None


def test_a_final_pass_bomb_wins_the_whole_trick():
    state = _before_closing_pass()
    closing, _ = final_pass_window(state)
    bomb = next(iter(legal_bomb_interrupts(closing, 2)))
    state, _, _, _ = step(closing, BombInterrupt(player=2, bomb=bomb))
    assert state.public.trick.leader == 2
    assert state.public.current_player == 3            # play continues from the bomber
    for _ in range(3):                                 # 3, 0, 1 pass
        state, _, _, info = step(state, PASS)
    assert info["trick_winner"] == 2
    assert info["trick_points"] == 10 + 4 * 5          # the led 10 and the bomb's 5s


def test_a_final_pass_bomb_beats_a_dragon_before_it_is_given_away():
    dragon = Single(DRAGON)
    state = _before_closing_pass(lead=dragon)
    plain, _, _, _ = step(state, PASS)
    assert isinstance(plain.public.pending_decision, DragonGivePending)
    closing, queue = final_pass_window(state)
    assert closing.public.pending_decision is None
    assert queue == (0, 2, 3)  # the owner is asked first (ADR-0048)


def test_bomb_windows_declined_closing_window_equals_the_plain_pass():
    state = _before_closing_pass()
    expected, _, _, _ = step(state, PASS)
    win = BombWindows()
    state, done, _ = win.apply(state, PASS, actor=3, in_window=False)
    assert not done and win.queue == [2, 3]
    for _ in range(2):
        actor, in_window = win.next_actor(state)
        assert in_window
        state, done, _ = win.apply(state, PASS, actor=actor, in_window=True)
    assert state == expected
    assert win.next_actor(state) == (expected.public.current_player, False)


def test_bomb_windows_runs_after_play_windows_as_before():
    lead = Single(_c(Suit.SWORD, 9))
    state = _leading({
        0: frozenset({lead.card}) | _filler(2),
        1: _filler(3),
        2: _bomb(5) | _filler(4),
        3: _filler(6),
    })
    win = BombWindows()
    state, done, _ = win.apply(state, lead, actor=0, in_window=False)
    assert win.queue == [2]

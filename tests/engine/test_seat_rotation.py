"""Seat rotation is a symmetry of the engine.

Turning the table k seats and then stepping must give the same state as stepping
and then turning the table. If a per-seat field were left un-rotated, the engine's
own update of that field would disagree and these tests would catch it.
"""

import random

import pytest

from tichu_engine import seat_rotation as sr
from tichu_engine.engine import step
from tichu_engine.legality import BombInterrupt, legal_actions, legal_bomb_interrupts
from tichu_engine.state import deal_for_schupfen


def test_every_state_field_is_classified():
    sr._check_field_lists()


def _rollout(seed):
    """Yield (state, action) pairs of a random round, with some bomb interrupts."""
    rng = random.Random(seed)
    state = deal_for_schupfen(seed)
    done = False
    while not done:
        action = None
        if state.public.pending_decision is None and rng.random() < 0.5:
            seats = list(range(4))
            rng.shuffle(seats)
            for seat in seats:
                bombs = list(legal_bomb_interrupts(state, seat))
                if bombs:
                    action = BombInterrupt(player=seat, bomb=rng.choice(bombs))
                    break
        if action is None:
            action = rng.choice(sorted(legal_actions(state), key=repr))
        yield state, action
        state, _, done, _ = step(state, action)


# 0-11 plus seeds whose rollouts contain bomb interrupts.
SEEDS = list(range(12)) + [16, 36, 43, 45, 59]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_step_commutes_with_rotation(seed, k):
    for state, action in _rollout(seed):
        rot = sr.rotate_game(state, k)
        assert rot.public.current_player == (state.public.current_player + k) % 4
        expected, _, done, _ = step(state, action)
        got, _, rot_done, _ = step(rot, sr.rotate_action(action, k))
        assert rot_done == done
        assert got == sr.rotate_game(expected, k)


@pytest.mark.parametrize("seed", range(4))
def test_private_view_commutes_with_rotation(seed):
    for state, _ in _rollout(seed):
        for seat in range(4):
            for k in (1, 2, 3):
                assert (sr.rotate_game(state, k).private_view((seat + k) % 4)
                        == sr.rotate_private(state.private_view(seat), k))


def test_four_rotations_are_identity():
    for state, _ in _rollout(99):
        s = state
        for _ in range(4):
            s = sr.rotate_game(s, 1)
        assert s == state


def test_rollouts_exercise_bombs_and_dragon():
    """Guard against the tests above passing because the random rollouts never
    reach the seat-carrying corners (interrupts, dragon gifts)."""
    kinds = set()
    for seed in SEEDS:
        for _, action in _rollout(seed):
            kinds.add(type(action).__name__)
    assert {"BombInterrupt", "DragonGive", "SchupfenPass", "MahjongWish"} <= kinds


def test_rotate_private_keeps_the_self_only_schupfen_fields():
    """`schupfen_received` and `schupfen_given` (#102) are by RELATIVE give
    direction, so turning the table leaves them unchanged. Checked on states
    after the exchange, where both are populated."""
    checked = 0
    for state, _ in _rollout(3):
        if state.schupfen_received[0] is None:
            continue
        for seat in range(4):
            pv = state.private_view(seat)
            assert all(c is not None for c in pv.schupfen_given)
            for k in (1, 2, 3):
                rot = sr.rotate_private(pv, k)
                assert rot.schupfen_received == pv.schupfen_received
                assert rot.schupfen_given == pv.schupfen_given
                checked += 1
    assert checked > 0

"""Featurizer v8 (ADR-0046): non-additive, Seat-Relative Encoding.

* Every per-seat section is ordered (me, next, partner, previous); `team_scores`
  is (mine, theirs). `current_player` is replaced by the relative Seat To Act.
* The acceptance property: turning the whole table `k` seats leaves the Feature
  Vector unchanged, for every Decision a seat can face (Schupfen, ordinary turn,
  Bomb Window poll, Mahjong Wish, Dragon gift).
* Bounded cleanup: `declined_top`, `lead_summary`, `pass_pressure` are dropped,
  each proven a deterministic function of sections that stay.
"""

import random

import numpy as np
import pytest

from tichu_engine import seat_rotation as sr
from tichu_engine.cards import Card, MAHJONG, Suit
from tichu_engine.combinations import Single
from tichu_engine.engine import step
from tichu_engine.legality import BombInterrupt, legal_actions, legal_bomb_interrupts
from tichu_engine.state import (
    DragonGivePending,
    MahjongWishPending,
    Play,
    PrivateState,
    PublicState,
    SchupfenPending,
    Trick,
    deal_for_schupfen,
)
from tichu_training import featurizer_v7_frozen as fz7
from tichu_training.featurizer import (
    FEATURIZER_OUTPUT_DIM,
    FEATURIZER_VERSION,
    SECTION_DIMS,
    SECTION_OFFSETS,
    featurize,
    mask_self_tichu_call,
)


def _section(vec, name, offsets=SECTION_OFFSETS, dims=SECTION_DIMS):
    return vec[offsets[name]:offsets[name] + dims[name]]


# ---------------------------------------------------------------------------
# Layout.
# ---------------------------------------------------------------------------

V8_LAYOUT = [
    ("own_hand", 56), ("hand_sizes", 4), ("team_scores", 2), ("round_points", 4),
    ("out_order", 16), ("tichu_callers", 4), ("grand_tichu_callers", 4),
    ("mahjong_wish", 15), ("seat_to_act", 4), ("phase", 5),
    ("trick_top_combo", 50), ("trick_passes", 4), ("trick_leader", 4),
    ("played_by", 224), ("schupfen_received", 168),
    ("declined_ctx", 54), ("declined_count", 18), ("declined_len", 6),
    ("declined_bomb", 3), ("declined_stakes", 3), ("wish_void", 39),
    ("wish_soft", 39), ("lead_profile", 9), ("pressure_profile", 6),
    ("card_play_time", 56),
]


def test_version_and_dim():
    assert FEATURIZER_VERSION == "v8"
    assert FEATURIZER_OUTPUT_DIM == 797


def test_layout_is_v7_minus_the_three_dropped_sections_in_v7_order():
    """ADR-0046 point 5: nothing is reordered or renamed beyond point 1's
    `current_player` -> `seat_to_act`. No `schupfen_given` in this build."""
    assert list(SECTION_DIMS.items()) == V8_LAYOUT
    for gone in ("current_player", "declined_top", "lead_summary",
                 "pass_pressure", "schupfen_given"):
        assert gone not in SECTION_DIMS


# ---------------------------------------------------------------------------
# Seat-Relative Encoding, worked example (seat 1 acting).
# ---------------------------------------------------------------------------


def _seat1_state() -> PrivateState:
    """Seat 1 to act. Absolute facts chosen so every per-seat section has a
    distinct value per seat; expected relative slots: me=1, next=2, partner=3,
    previous=0."""
    hand = frozenset({Card(Suit.JADE, r) for r in range(2, 7)})  # 5 cards
    trick = (
        Trick.empty()
        .add_play(player=2, combination=Single(Card(Suit.STAR, 9)))
        .add_pass(player=3)
        .add_pass(player=0)
    )
    public = PublicState(
        current_player=1,
        hand_sizes=(0, 5, 9, 12),
        scores=(150, 320),  # team 0 = seats {0,2}, team 1 = seats {1,3}
        trick=trick,
        round_points_by_player=(10, 20, 30, 40),
        out_order=(0,),
        tichu_callers=frozenset({3}),
        grand_tichu_callers=frozenset({2}),
    )
    return PrivateState(player=1, hand=hand, public=public)


def test_per_seat_sections_are_me_next_partner_previous():
    vec = featurize(_seat1_state())
    np.testing.assert_allclose(_section(vec, "hand_sizes"),
                               [5 / 14, 9 / 14, 12 / 14, 0.0])
    np.testing.assert_allclose(_section(vec, "round_points"),
                               [0.20, 0.30, 0.40, 0.10])
    np.testing.assert_array_equal(_section(vec, "tichu_callers"), [0, 0, 1, 0])
    np.testing.assert_array_equal(_section(vec, "grand_tichu_callers"), [0, 1, 0, 0])
    np.testing.assert_array_equal(_section(vec, "trick_passes"), [0, 0, 1, 1])
    out = _section(vec, "out_order").reshape(4, 4)
    np.testing.assert_array_equal(out[0], [0, 0, 0, 1])  # first out = previous
    assert out[1:].sum() == 0


def test_team_scores_are_mine_then_theirs_at_round_start():
    """Engine `scores` (150, 320) include this round's banked trick points
    (10, 20, 30, 40); v8 reads the round-START total (#104): mine (team 1) =
    320 - 20 - 40 = 260, theirs (team 0) = 150 - 10 - 30 = 110."""
    vec = featurize(_seat1_state())
    np.testing.assert_allclose(_section(vec, "team_scores"), [0.260, 0.110])


def test_seat_to_act_is_me_on_an_ordinary_turn():
    np.testing.assert_array_equal(
        _section(featurize(_seat1_state()), "seat_to_act"), [1, 0, 0, 0])


def test_seat_to_act_names_the_turn_holder_in_a_bomb_window_poll():
    """Polled seat 3 bombing out of turn while seat 1 holds the turn: the seat
    to act is seat 1, which is 'partner' from seat 3."""
    st = _seat1_state()
    hand = frozenset({Card(s, 8) for s in Suit})
    public = PublicState(
        current_player=1, hand_sizes=(0, 5, 9, 4), scores=(0, 0),
        trick=st.public.trick,
    )
    vec = featurize(PrivateState(player=3, hand=hand, public=public))
    np.testing.assert_array_equal(_section(vec, "seat_to_act"), [0, 0, 1, 0])


def test_mask_self_tichu_call_zeros_relative_slot_zero_only():
    st = _seat1_state()
    public = PublicState(
        current_player=1, hand_sizes=st.public.hand_sizes, scores=(0, 0),
        trick=Trick.empty(), tichu_callers=frozenset({0, 1, 3}),
    )
    vec = featurize(PrivateState(player=1, hand=st.hand, public=public))
    np.testing.assert_array_equal(_section(vec, "tichu_callers"), [1, 0, 1, 1])
    mask_self_tichu_call(vec)
    np.testing.assert_array_equal(_section(vec, "tichu_callers"), [0, 0, 1, 1])


# ---------------------------------------------------------------------------
# The acceptance property: rotation invariance over random rollouts.
# ---------------------------------------------------------------------------


def _rollout(seed):
    """Every state of one random round from the Schupfen on, with Bomb
    Interrupts taken at random so the out-of-turn corners are reached."""
    rng = random.Random(seed)
    state = deal_for_schupfen(seed)
    done = False
    while not done:
        yield state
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
        state, _, done, _ = step(state, action)


# Seeds 16, 36, 43, 45, 59 reach Bomb Interrupts (see test_seat_rotation).
SEEDS = list(range(8)) + [16, 36, 43, 45, 59]


def _decision_views():
    """(kind, PrivateState) for every seat at every rollout state. A seat other
    than the current player at an ordinary play state is a Bomb Window poll."""
    for seed in SEEDS:
        for state in _rollout(seed):
            pending = state.public.pending_decision
            for seat in range(4):
                if isinstance(pending, SchupfenPending):
                    kind = "schupfen"
                elif isinstance(pending, MahjongWishPending):
                    kind = "wish"
                elif isinstance(pending, DragonGivePending):
                    kind = "dragon"
                elif seat == state.public.current_player:
                    kind = "play"
                else:
                    kind = "bomb_window"
                yield kind, state.private_view(seat)


def test_rollouts_cover_every_decision_kind():
    kinds = {kind for kind, _ in _decision_views()}
    assert kinds == {"schupfen", "play", "bomb_window", "wish", "dragon"}


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_feature_vector_is_invariant_to_seat_rotation(k):
    """`featurize(rotate_private(pv, k)) == featurize(pv)` (ADR-0046 point 1)."""
    n = 0
    for kind, pv in _decision_views():
        rotated = sr.rotate_private(pv, k)
        if k:
            assert rotated.player != pv.player
        np.testing.assert_array_equal(
            featurize(rotated), featurize(pv),
            err_msg=f"{kind} decision, seat {pv.player}, k={k}",
        )
        n += 1
    assert n > 1000


def test_v7_was_not_rotation_invariant():
    """Guards the property test against a rotation that does nothing: the same
    states DO move the absolute-seat v7 vector."""
    moved = sum(
        not np.array_equal(fz7.featurize(sr.rotate_private(pv, 1)), fz7.featurize(pv))
        for _, pv in _decision_views()
    )
    assert moved > 0


# ---------------------------------------------------------------------------
# Bounded cleanup: each dropped section is a function of surviving ones.
# The dropped values are read from the frozen v7 vector; the derivation reads
# only the v8 vector of the same state.
# ---------------------------------------------------------------------------


def _v7(vec7, name):
    return _section(vec7, name, fz7.SECTION_OFFSETS, fz7.SECTION_DIMS)


def _all_views():
    return [pv for _, pv in _decision_views()]


def test_declined_top_is_max_over_declined_ctx_contexts():
    nonzero = 0
    for pv in _all_views():
        v8, v7 = featurize(pv), fz7.featurize(pv)
        derived = _section(v8, "declined_ctx").reshape(3, 6, 3).max(axis=2)
        np.testing.assert_array_equal(derived.reshape(-1), _v7(v7, "declined_top"))
        nonzero += bool(derived.any())
    assert nonzero > 0


def test_lead_summary_is_the_first_two_lead_profile_values():
    nonzero = 0
    for pv in _all_views():
        v8, v7 = featurize(pv), fz7.featurize(pv)
        derived = _section(v8, "lead_profile").reshape(3, 3)[:, :2]
        np.testing.assert_array_equal(derived.reshape(-1), _v7(v7, "lead_summary"))
        nonzero += bool(derived.any())
    assert nonzero > 0


def test_pass_pressure_is_the_first_pressure_profile_value():
    nonzero = 0
    for pv in _all_views():
        v8, v7 = featurize(pv), fz7.featurize(pv)
        derived = _section(v8, "pressure_profile").reshape(3, 2)[:, 0]
        np.testing.assert_array_equal(derived, _v7(v7, "pass_pressure"))
        nonzero += bool(derived.any())
    assert nonzero > 0


def test_surviving_sections_carry_over_from_v7_for_seat_zero():
    """Sanity on 'nothing else is reordered': for seat 0 (where relative ==
    absolute, and mine == team 0) every v8 section equals the v7 one, with
    `seat_to_act` equal to v7's `current_player`. `team_scores` is exempt:
    v8 reads the round-start total, v7 the raw drifting `scores` (#104)."""
    for pv in _all_views():
        if pv.player != 0:
            continue
        v8, v7 = featurize(pv), fz7.featurize(pv)
        for name in SECTION_DIMS:
            if name == "team_scores":
                continue
            v7_name = "current_player" if name == "seat_to_act" else name
            np.testing.assert_array_equal(_section(v8, name), _v7(v7, v7_name), err_msg=name)

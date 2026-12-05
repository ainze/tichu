"""Parity test for the share-not-mirror call emit (ADR-0020).

The consolidated `parse_bsw` pass feeds `tichu_examples_for_round` the round's
*full* replay; the standalone `ParquetCallDataset` feeds it an *early-stopped*
replay. Both must yield identical Tichu examples — the first non-Pass-Play
states are the same whether or not the replay continued past them. This is the
one place two different state-derivation routes must agree, so it is pinned
directly rather than relying on the round-trip tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tichu_training.bc.call_emit import tichu_examples_for_round
from tichu_training.bc.call_training import _all_seats_have_first_play
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.replay import replay_round


_SAMPLES = Path(__file__).resolve().parents[3] / "sample"


def test_tichu_extraction_is_invariant_to_replay_truncation():
    seen_rounds = 0
    for tch in sorted(_SAMPLES.glob("*.tch")):
        game = parse_tch(tch.read_bytes().decode("utf-8"), game_id=tch.stem)
        for rnd in game.rounds:
            full = replay_round(rnd)
            if full.final_state is None:
                continue
            early = replay_round(rnd, early_stop=_all_seats_have_first_play)
            kw = dict(skill_lookup={}, neutral_decile=10, sample_weight=1.0)
            from_full = tichu_examples_for_round(rnd, full, **kw)
            from_early = tichu_examples_for_round(rnd, early, **kw)
            assert len(from_full) == len(from_early)
            for a, b in zip(from_full, from_early):
                np.testing.assert_array_equal(a.features, b.features)
                assert a.target == b.target
                assert a.skill_decile == b.skill_decile
                assert a.sample_weight == b.sample_weight
            seen_rounds += 1
    assert seen_rounds > 0, "no validated rounds in sample data — fixture broken"


def test_grand_rows_are_featurized_with_seat_to_act_me():
    """ADR-0046 point 2: each seat's Grand Tichu row has Seat To Act = "me"
    (the v7-era `current_player=0` pin is gone), and its own 8 cards."""
    from tichu_engine.state import GameState, PublicState, Trick
    from tichu_training.bc.call_emit import grand_tichu_examples_for_round
    from tichu_training.featurizer import SECTION_DIMS, SECTION_OFFSETS, featurize

    tch = sorted(_SAMPLES.glob("*.tch"))[0]
    rnd = parse_tch(tch.read_bytes().decode("utf-8"), game_id=tch.stem).rounds[0]
    examples = grand_tichu_examples_for_round(
        rnd, skill_lookup={}, neutral_decile=10, sample_weight=1.0,
    )
    off, dim = SECTION_OFFSETS["seat_to_act"], SECTION_DIMS["seat_to_act"]
    for seat, ex in enumerate(examples):
        np.testing.assert_array_equal(ex.features[off:off + dim], [1, 0, 0, 0])
        hands = tuple(frozenset(h) for h in rnd.pre_deal_hands)
        expected = featurize(GameState(hands=hands, public=PublicState(
            current_player=seat, hand_sizes=(8, 8, 8, 8), scores=(0, 0),
            trick=Trick.empty(),
            grand_tichu_callers=_visible(ex, seat),
        )).private_view(seat))
        np.testing.assert_array_equal(ex.features, expected)


# --- #103: Grand Tichu rows see the callers declared before them -------------

def _grand_section(features):
    from tichu_training.featurizer import SECTION_DIMS, SECTION_OFFSETS

    off = SECTION_OFFSETS["grand_tichu_callers"]
    return list(features[off:off + SECTION_DIMS["grand_tichu_callers"]])


def _visible(ex, me):
    """The absolute seats an example's (relative) grand-caller section shows."""
    return frozenset((me + r) % 4 for r, v in enumerate(_grand_section(ex.features)) if v)


def _round_with_grand_lines(line_seats):
    """A sample round whose Grosses Tichu lines are `line_seats`, in log order."""
    import dataclasses

    from tichu_training.bsw.records import ParsedAction

    tch = sorted(_SAMPLES.glob("*.tch"))[0]
    rnd = parse_tch(tch.read_bytes().decode("utf-8"), game_id=tch.stem).rounds[0]
    others = tuple(a for a in rnd.plays if a.kind != "grand_tichu")
    lines = tuple(ParsedAction(player=s, kind="grand_tichu") for s in line_seats)
    return dataclasses.replace(
        rnd, grand_tichu_callers=frozenset(line_seats), plays=lines + others,
    )


def _grand_rows(line_seats, game_id="g103"):
    from tichu_training.bc.call_emit import grand_tichu_examples_for_round

    return grand_tichu_examples_for_round(
        _round_with_grand_lines(line_seats), skill_lookup={}, neutral_decile=10,
        sample_weight=1.0, game_id=game_id,
    )


def _sections(line_seats, game_id="g103"):
    return [_grand_section(ex.features) for ex in _grand_rows(line_seats, game_id)]


def test_grand_rows_with_no_callers_see_nobody():
    for sec in _sections(()):
        assert sec == [0, 0, 0, 0]


def test_a_single_grand_caller_sees_nobody_and_never_its_own_call():
    secs = _sections((1,))
    assert secs[1] == [0, 0, 0, 0]
    for sec in secs:
        assert sec[0] == 0  # the own ("me") bit is never set — it is the label


def test_later_caller_sees_earlier_partner_call_not_vice_versa():
    # Log order 3 then 1 (not seat order). Seats 1 and 3 are partners.
    secs = _sections((3, 1))
    assert secs[3] == [0, 0, 0, 0]
    assert secs[1] == [0, 0, 1, 0]  # seat 3 in seat 1's partner slot


def test_later_caller_sees_earlier_opponent_call_in_previous_slot():
    secs = _sections((0, 1))
    assert secs[0] == [0, 0, 0, 0]
    assert secs[1] == [0, 0, 0, 1]  # seat 0 is seat 1's previous seat


def test_later_caller_sees_earlier_opponent_call_in_next_slot():
    secs = _sections((2, 1))
    assert secs[2] == [0, 0, 0, 0]
    assert secs[1] == [0, 1, 0, 0]  # seat 2 is seat 1's next seat


def test_duplicated_grand_line_keeps_the_first_occurrence():
    # BSW data quirk: the same seat listed twice. Order is 3, 1 — not 1, 3.
    assert _sections((3, 1, 3)) == _sections((3, 1))
    assert _sections((3, 1, 3))[3] == [0, 0, 0, 0]


def test_grand_caller_order_dedups_in_log_order():
    from tichu_training.bc.call_emit import grand_caller_order

    assert grand_caller_order(_round_with_grand_lines((3, 1, 3, 0))) == (3, 1, 0)


def test_non_caller_visibility_is_deterministic_per_game_round_seat():
    from tichu_training.bc.call_emit import visible_grand_callers

    order = (3, 1)
    for gid in ("a", "b", "c"):
        first = visible_grand_callers(order, 0, game_id=gid, round_index=4)
        assert first == visible_grand_callers(order, 0, game_id=gid, round_index=4)
    assert _sections((3, 1), "g") == _sections((3, 1), "g")


def test_non_caller_sees_a_prefix_of_the_caller_order():
    from tichu_training.bc.call_emit import visible_grand_callers

    order = (3, 1)
    prefixes = {frozenset(), frozenset({3}), frozenset({3, 1})}
    seen = {
        visible_grand_callers(order, 0, game_id=f"g{i}", round_index=0)
        for i in range(200)
    }
    assert seen == prefixes  # every slot reachable, nothing else


def test_visible_count_distribution_is_label_independent_under_the_null():
    """Null world: seats call independently, nobody sees anyone, the log order
    is random. Given k OTHER callers, the number of callers a row sees must be
    distributed the same for callers (label 1) and non-callers (label 0) —
    otherwise the visible caller list encodes the label. The "non-caller sees
    ALL callers" rule fails this (non-callers would always see k)."""
    import random
    from collections import Counter

    from tichu_training.bc.call_emit import visible_grand_callers

    rng = random.Random(103)
    counts = {1: Counter(), 0: Counter()}  # label -> Counter[(k, n_visible)]
    for r in range(20000):
        calls = [s for s in range(4) if rng.random() < 0.4]
        rng.shuffle(calls)
        for seat in range(4):
            label = int(seat in calls)
            k = len(calls) - label
            n = len(visible_grand_callers(
                tuple(calls), seat, game_id=f"null{r}", round_index=r % 17,
            ))
            counts[label][(k, n)] += 1
    for k in (1, 2):
        for label in (0, 1):
            total = sum(c for (kk, _n), c in counts[label].items() if kk == k)
            assert total > 500
            for n in range(k + 1):
                share = counts[label][(k, n)] / total
                assert abs(share - 1 / (k + 1)) < 0.04, (k, label, n, share)


def test_caller_rows_agree_with_eval_and_rollout_grand_states():
    """Training and the runners agree on `grand_tichu_callers` at the Grand
    Tichu decision: a caller's row shows exactly the callers declared before it.
    With the log in seat order (how `_ask_grand` / `_solicit_grand` ask), each
    calling seat's training row equals the featurized state the runners build."""
    # The rollout builds its Grand Tichu state with the same shared builder.
    from tichu_engine.state import grand_tichu_decision_state
    from tichu_eval.play_full import _ask_grand
    from tichu_training.featurizer import featurize

    callers = (0, 1, 3)  # seat order; 3 called over partner 1 (eval asks anyway)
    rows = _grand_rows(callers)
    prefixes = _round_with_grand_lines(callers).pre_deal_hands

    class Scripted:
        def __init__(self, call):
            self.call = call

        def should_call(self, _private, kind):
            return kind == "grand" and self.call

    seen_states = {}
    _ask_grand(
        [Scripted(s in callers) for s in range(4)], prefixes,
        lambda seat, _kind, state, _called: seen_states.__setitem__(seat, state),
    )
    for seat in callers:
        eval_state = seen_states[seat]
        rollout_state = grand_tichu_decision_state(
            prefixes, seat,
            grand_tichu_callers=frozenset(c for c in callers if c < seat),
        )
        assert eval_state.public.grand_tichu_callers == \
            rollout_state.public.grand_tichu_callers
        np.testing.assert_array_equal(
            rows[seat].features, featurize(eval_state.private_view(seat)),
        )
        np.testing.assert_array_equal(
            rows[seat].features, featurize(rollout_state.private_view(seat)),
        )

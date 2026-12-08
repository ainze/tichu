"""Regression (review note 2026-12-05, S3): the BSW replay must not show a
Tichu call before it is made.

The replay used to start every round with the round's FINAL `tichu_callers`, so
every BC play row before a call already saw the caller (3.6% of play rows in a
1,500-game sample, 0.5% their own future call). A call now enters the state at
its position in the action stream; only certain pre-exchange header calls
(`pre_schupfen_tichu_callers`) are visible from the start. Grand Tichu calls
are all made before the exchange, so they stay visible from the start.
"""

from pathlib import Path

from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.records import pre_schupfen_tichu_callers
from tichu_training.bsw.replay import replay_round

_ROOT = Path(__file__).resolve().parents[3]
_FILES = sorted((_ROOT / "sample").glob("*.tch")) + sorted(
    (Path(__file__).parent / "data").glob("*.tch"))


def _rounds():
    for f in _FILES:
        game = parse_tch(f.read_text(encoding="utf-8"), game_id=f.stem)
        yield from game.rounds


def test_a_tichu_call_is_visible_only_after_it_is_made():
    checked_rounds = later_calls = 0
    for rnd in _rounds():
        replay = replay_round(rnd)
        if replay.illegal_action is not None:
            continue
        checked_rounds += 1
        called = set(pre_schupfen_tichu_callers(rnd))
        for (parsed, _concrete), pre_state in zip(replay.decisions, replay.pre_decision_states):
            if parsed.kind == "tichu":
                if parsed.player not in called:
                    later_calls += 1
                called.add(parsed.player)
                continue
            if pre_state is None:
                continue
            assert set(pre_state.public.tichu_callers) <= called, (
                rnd.round_index, parsed, pre_state.public.tichu_callers, called)
            assert pre_state.public.grand_tichu_callers == rnd.grand_tichu_callers
        # Every call of the round still reaches scoring: the replayed round score
        # (callers are cleared at round end, so check the score, not the set).
        assert replay.final_state.public.scores == rnd.ergebnis, rnd.round_index
    assert checked_rounds > 0
    assert later_calls > 0, "no in-play Tichu call in the sample files"

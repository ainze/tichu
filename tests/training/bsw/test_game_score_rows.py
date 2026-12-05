"""Every BC row the parse pass emits carries the round-start game score (#104).

One consolidated replay feeds the BC, call (Tichu + synthetic Grand Tichu) and
synthetic Schupfen bundles; each must featurise `team_scores` as the game
total at the start of the row's round, (mine, theirs) / 1000.
"""

from pathlib import Path

import numpy as np
import pytest

from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.records import round_start_scores
from tichu_training.bsw.to_parquet import _process_game
from tichu_training.featurizer import SECTION_OFFSETS

_SAMPLES = Path(__file__).resolve().parents[3] / "sample"
_TS = SECTION_OFFSETS["team_scores"]


@pytest.fixture(scope="module")
def processed():
    game = parse_tch((_SAMPLES / "2417500.tch").read_text(encoding="utf-8"), game_id="2417500")
    result = _process_game(
        game, skill_lookup={}, recency_cutoff_game_id=0, recency_weight=1.0,
        bundle_tasks=frozenset({"bc", "calls", "schupfen"}),
    )
    starts = dict(zip((r.round_index for r in game.rounds), round_start_scores(game)))
    return result, starts


def _ts(features) -> tuple[float, float]:
    return (round(float(features[_TS]) * 1000), round(float(features[_TS + 1]) * 1000))


def _oriented(start) -> set[tuple[int, int]]:
    """The two seat orientations of a team score: (mine, theirs)."""
    return {(start[0], start[1]), (start[1], start[0])}


def test_fixture_has_rounds_with_a_nonzero_start(processed):
    result, starts = processed
    assert result.rounds_matched == result.rounds_total
    assert sum(1 for s in starts.values() if s != (0, 0)) >= 2


@pytest.mark.parametrize("bundle", ["call_grand_examples", "call_tichu_examples",
                                    "schupfen_examples"])
def test_call_and_schupfen_rows_carry_their_rounds_start_score(processed, bundle):
    result, starts = processed
    rows = getattr(result, bundle)
    assert rows
    for ex in rows:
        assert _ts(ex.features) in _oriented(starts[ex.round_id])
    assert any(_ts(ex.features) != (0, 0) for ex in rows)


def test_bc_rows_carry_the_round_start_scores_only(processed):
    """BC rows carry no round id; their team_scores must be exactly the set of
    round-start totals (both orientations) — never a mid-round drifted one."""
    result, starts = processed
    seen = {_ts(ex.features) for ex in result.bc_examples}
    allowed = set().union(*(_oriented(s) for s in starts.values()))
    assert seen <= allowed
    assert len(seen) > 2  # several rounds' starts, not just 0-0


def test_schupfen_rows_are_seat_relative(processed):
    """Mine first: seat 0/2 rows read (team0, team1), seat 1/3 the swap. A
    round with unequal team totals shows both orders among its four rows."""
    result, starts = processed
    rid, start = next((r, s) for r, s in starts.items() if s[0] != s[1])
    vals = [_ts(ex.features) for ex in result.schupfen_examples if ex.round_id == rid]
    assert sorted(vals) == sorted([start, start[::-1]] * 2)
    assert np.isfinite([v for pair in vals for v in pair]).all()

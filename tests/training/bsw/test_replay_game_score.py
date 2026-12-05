"""BC replay starts each round at the game's running total (#104, ADR-0046).

v8's `team_scores` is the game score at ROUND START, (mine, theirs) / 1000.
The engine credits trick points to `public.scores` mid-round, so these tests
pin both halves: replay seeds the round-start total, and the featurised
`team_scores` stays at that total for every decision of the round.
"""

from pathlib import Path

import pytest

from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.records import round_start_scores
from tichu_training.bsw.replay import replay_round
from tichu_training.featurizer import SECTION_OFFSETS, featurize

_SAMPLES = Path(__file__).resolve().parents[3] / "sample"
_TS = SECTION_OFFSETS["team_scores"]


@pytest.fixture(scope="module")
def game():
    return parse_tch((_SAMPLES / "2417500.tch").read_text(encoding="utf-8"), game_id="2417500")


def test_fixture_is_a_multi_round_game_with_nonzero_running_total(game):
    starts = round_start_scores(game)
    assert len(starts) >= 3
    assert starts[2] != (0, 0)


def test_replay_seeds_the_round_start_score_and_still_matches_ergebnis(game):
    """Seeding (s0, s1) moves the whole round by that offset: the first
    decision sees it, and the round's own result (final - start) is still
    exactly BSW's Ergebnis — the score-mismatch check keeps working."""
    starts = round_start_scores(game)
    for parsed, start in zip(game.rounds, starts):
        replay = replay_round(parsed, start_scores=start)
        assert replay.final_state is not None
        first = next(s for s in replay.pre_decision_states if s is not None)
        assert first.public.scores == start
        assert replay.round_scores == parsed.ergebnis


def test_default_replay_still_starts_at_zero(game):
    replay = replay_round(game.rounds[1])
    first = next(s for s in replay.pre_decision_states if s is not None)
    assert first.public.scores == (0, 0)
    assert replay.final_state.public.scores == game.rounds[1].ergebnis


def test_featurised_team_scores_hold_the_round_start_total_all_round(game):
    """Trick points land in `public.scores` mid-round; v8's team_scores must
    NOT drift with them. Every decision of every round featurises the
    round-start total, seat-relative (mine, theirs)."""
    starts = round_start_scores(game)
    checked = drifted_engine = 0
    for parsed, start in zip(game.rounds, starts):
        replay = replay_round(parsed, start_scores=start)
        for (action, _), state in zip(replay.decisions, replay.pre_decision_states):
            if state is None:
                continue
            seat = action.player
            vec = featurize(state.private_view(seat))
            mine, theirs = start[seat % 2], start[1 - seat % 2]
            assert vec[_TS] == pytest.approx(mine / 1000.0)
            assert vec[_TS + 1] == pytest.approx(theirs / 1000.0)
            checked += 1
            if state.public.scores != start:
                drifted_engine += 1
    assert checked > 100
    # The engine's own `scores` really does move mid-round — so the test
    # above would catch a featurizer that read it raw.
    assert drifted_engine > 0

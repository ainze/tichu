"""Pre-Schupfen Tichu calls reach the Schupfen BC rows (#105).

BSW writes a Tichu call into the round header (before `Schupfen:`) in two
cases: a real pre-schupfen call, and the ROUND STARTER's call, which is made
after the exchange but logged in the header anyway. Only a non-starter's
header call is certainly pre-schupfen; the starter's must be dropped or the
rows leak post-schupfen information (~14x more starter calls than real ones).
Calls logged inside `Rundenverlauf` are post-schupfen.

Both fixtures are real BSW rounds:
* `game_454_header_calls.tch` (game 454, round 11): header `Tichu:` lines for
  seat 0 (not the starter) and seat 3 (the starter: first to play).
* `game_100952.tch` round 0: no header call; seat 0 calls at the top of
  `Rundenverlauf`, BEFORE the starter's first play — so "tichu actions before
  the first play" is not the same thing as "header calls".
"""

from pathlib import Path

import numpy as np

from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.rust_replay import replay_game_rust
from tichu_training.featurizer import SECTION_DIMS, SECTION_OFFSETS

_DATA = Path(__file__).resolve().parents[1] / "bsw" / "data"


def _game(name: str):
    return parse_tch((_DATA / name).read_text(encoding="utf-8"), game_id=name)


def _round(name: str, index: int = 0):
    return _game(name).rounds[index]


def _tichu_callers_section(features: np.ndarray) -> np.ndarray:
    off = SECTION_OFFSETS["tichu_callers"]
    return features[off:off + SECTION_DIMS["tichu_callers"]]


def _rows(name: str, index: int = 0):
    """The Schupfen rows' Feature Vectors of one Round, by seat, from the Rust replay."""
    (_, _, result), = replay_game_rust(_game(name), only_rounds={_round(name, index).round_index})
    assert isinstance(result, dict), result
    rows = {int(seat): f for kind, seat, f in zip(result["kind"], result["seat"], result["features"])
            if kind == 3}
    assert sorted(rows) == [0, 1, 2, 3]
    return [rows[s] for s in range(4)]


def test_fixture_is_the_header_call_round_we_think_it_is():
    parsed = _round("game_454_header_calls.tch")
    assert parsed.tichu_callers == {0, 3}
    first_actor = next(a.player for a in parsed.plays if a.kind in ("play", "pass"))
    assert first_actor == 3


def test_non_starter_header_call_appears_in_every_seats_schupfen_row():
    rows = _rows("game_454_header_calls.tch")
    for seat, row in enumerate(rows):
        sec = _tichu_callers_section(row)
        assert sec[(0 - seat) % 4] == 1.0, f"seat {seat} does not see seat 0's call"


def test_starter_header_call_is_dropped():
    rows = _rows("game_454_header_calls.tch")
    for seat, row in enumerate(rows):
        sec = _tichu_callers_section(row)
        assert sec[(3 - seat) % 4] == 0.0, (
            f"seat {seat} sees the starter's (post-exchange) call"
        )
        assert sec.sum() == 1.0


def test_partner_call_lands_in_the_partner_slot_of_the_partners_row():
    # Seat 2 is seat 0's partner: relative slot 2 ("partner"), and only that.
    rows = _rows("game_454_header_calls.tch")
    np.testing.assert_array_equal(
        _tichu_callers_section(rows[2]),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    )
    # Opponents see the same caller as "previous" (seat 1) and "next" (seat 3).
    np.testing.assert_array_equal(
        _tichu_callers_section(rows[1]),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        _tichu_callers_section(rows[3]),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    )


def test_call_logged_in_rundenverlauf_is_not_a_pre_schupfen_call():
    parsed = _round("game_100952.tch", 0)
    # Seat 0 calls at the very top of Rundenverlauf, before seat 2 leads.
    assert 0 in parsed.tichu_callers
    assert parsed.plays[0].kind == "tichu" and parsed.plays[0].player == 0
    for row in _rows("game_100952.tch", 0):
        assert not _tichu_callers_section(row).any()

"""The Behavioral Drift Benchmark's rows from Rust (ADR-0050 phase 6) equal the
Python recorder's: the same Rounds played move for move give the same row per
Decision and the same Round outcome, and replayed human BSW Rounds give the same
human reference rows."""
import math
import random
import sys
from pathlib import Path

import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from tichu_engine.legality import Pass, legal_actions_for  # noqa: E402
from tichu_eval.drift_human import record_human_round  # noqa: E402
from tichu_eval.drift_recorder import RoundTracker, decision_row, round_row  # noqa: E402
from tichu_eval.full_position_pool import generate_full_position_pool  # noqa: E402
from tichu_eval.play_full import play_full_round  # noqa: E402
from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.records import rounds_with_start_scores  # noqa: E402
from tichu_training.bsw.rust_replay import _bits, round_input  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[2] / "rust" / "parity"))
from trace import encode  # noqa: E402

DATA = Path(__file__).parents[1] / "training" / "bsw" / "data"
_SKIP = {"deal", "half", "team", "is_subject"}


class Wild:
    """Random legal moves, Passing less often than not, and random Calls."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def act(self, private):
        legal = sorted(legal_actions_for(private), key=encode)
        plays = [a for a in legal if not isinstance(a, Pass)]
        if plays and self.rng.random() < 0.7:
            return self.rng.choice(plays)
        return self.rng.choice(legal)

    def should_call(self, private, kind):
        return self.rng.random() < (0.1 if kind == "grand" else 0.25)


def _same(py: dict, ru: dict, what: str):
    for k, v in py.items():
        if k in _SKIP:
            continue
        w = ru[k]
        if isinstance(v, float) and isinstance(w, float) and math.isnan(v):
            assert math.isnan(w), what
        else:
            assert v == w and type(v) is type(w) or (isinstance(v, tuple) and tuple(w) == v), \
                f"{what}.{k}: {v!r} != {w!r}"
    assert set(ru) - set(py) <= {"seat", "kind"}, f"{what}: extra {set(ru) - set(py)}"


def _python_round(pos, agents):
    rows, moves, grand = [], [], [False] * 4
    tracker = RoundTracker()

    def on_decision(seat, kind, state, action):
        tracker.observe(kind, action)
        rows.append(decision_row(seat, kind, state, action, deal=0, half=0, subject=frozenset()))
        if kind == "grand":
            grand[seat] = bool(action)
        elif kind == "tichu":
            b, s, _ = moves[-1]
            moves[-1] = (b, s, int(bool(action)))
        else:
            moves.append((encode(action), seat, -1))

    result = play_full_round(agents, pos.state, pos.grand_prefixes,
                             decision_observer=on_decision, collect_telemetry=True)
    tel = result.telemetry
    outcome = round_row(
        deal=0, half=0, subject_team=0, totals=result.total, call_bonus=result.call_bonus,
        grand_callers=tuple(s for s in range(4) if tel.grand_called[s]),
        tichu_callers=tuple(s for s in range(4) if tel.tichu_called[s]),
        out_order=tel.out_order, tricks_won=tuple(tel.tricks_won),
        tricks_total=tel.tricks_total, tracker=tracker)
    # A Tichu Call is logged before the move it precedes, a Tichu row after it.
    arg = ([_bits(h) for h in pos.state.hands], [_bits(h) for h in pos.grand_prefixes],
           tuple(pos.state.public.scores), grand, moves)
    return rows, outcome, arg


def _same_outcome(py: dict, ru: dict, what: str):
    ru = dict(ru)
    ru["total_0"], ru["total_1"] = ru.pop("totals")
    ru["call_bonus_0"], ru["call_bonus_1"] = ru.pop("call_bonus")
    out = tuple(ru["out_order"])
    ru["slam_team"] = out[0] % 2 if len(out) >= 2 and out[0] % 2 == out[1] % 2 else None
    for k in ("deal", "half", "subject_team"):
        ru[k] = py[k]
    _same(py, ru, what)


@pytest.mark.parametrize("seed", range(4))
def test_played_rounds_give_the_same_rows(seed):
    positions = generate_full_position_pool(seed=1000 + seed, n=40)
    for i, pos in enumerate(positions):
        agents = tuple(Wild(seed * 1000 + i * 4 + s) for s in range(4))
        rows, outcome, arg = _python_round(pos, agents)
        ru_rows, ru_outcome = rs.drift_replay([arg])[0]
        assert len(ru_rows) == len(rows), f"round {i}"
        for j, (a, b) in enumerate(zip(rows, ru_rows)):
            assert (a["seat"], a["kind"]) == (b["seat"], b["kind"]), f"round {i} row {j}"
            _same(a, b, f"round {i} row {j} {a['kind']}")
        _same_outcome(outcome, ru_outcome, f"round {i}")


@pytest.mark.parametrize("path", sorted(DATA.glob("*.tch")), ids=lambda p: p.stem)
def test_human_rounds_give_the_same_rows(path):
    game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
    for parsed, start in rounds_with_start_scores(game):
        logs = record_human_round(parsed, deal=0, game=game.game_id, subject_teams=(0,),
                                  start_scores=start)
        try:
            inp = round_input(parsed, start)
        except ValueError:
            assert logs is None
            continue
        tichu = sum(1 << s for s in parsed.tichu_callers)
        got = rs.drift_bsw([(inp, [_bits(h) for h in parsed.pre_deal_hands],
                             tuple(parsed.ergebnis), tichu)])[0]
        if logs is None:
            assert got is None, f"round {parsed.round_index}"
            continue
        ru_rows, ru_outcome = got
        rows = logs[0].decisions
        assert len(ru_rows) == len(rows), f"round {parsed.round_index}"
        for j, (a, b) in enumerate(zip(rows, ru_rows)):
            assert (a["seat"], a["kind"]) == (b["seat"], b["kind"]), f"round {parsed.round_index} row {j}"
            _same(a, b, f"round {parsed.round_index} row {j} {a['kind']}")
        _same_outcome(logs[0].round, ru_outcome, f"round {parsed.round_index}")

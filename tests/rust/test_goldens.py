"""Rust against the frozen answers of the retired Python engine (`goldens.py`):
the consolidated BSW build of the fixture games, and the Behavioral Drift
Benchmark rows of played and human Rounds."""
import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from .goldens import canon, digest, load  # noqa: E402
from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.records import rounds_with_start_scores  # noqa: E402
from tichu_training.bsw.rust_replay import _bits, round_input  # noqa: E402
from tichu_training.bsw.to_parquet import _process_game  # noqa: E402

from pathlib import Path  # noqa: E402

BSW = Path(__file__).parents[1] / "training" / "bsw" / "data"
FIELDS = ("records", "bc_examples", "call_tichu_examples", "call_grand_examples", "schupfen_examples")
BUNDLE = load("bundle")


@pytest.mark.parametrize("key", sorted(BUNDLE))
def test_bsw_build_matches_the_frozen_rows(key):
    stem, sfp = key.split("/")
    game = parse_tch((BSW / f"{stem}.tch").read_text(encoding="utf-8"), game_id=stem)
    r = _process_game(game, engine="rust", skill_lookup={}, recency_cutoff_game_id=0,
                      recency_weight=1.0, bundle_tasks=frozenset({"bc", "calls", "schupfen"}),
                      skip_forced_play=bool(int(sfp)))
    want = BUNDLE[key]
    assert [r.rounds_total, r.rounds_matched] == want["rounds"]
    assert [[f.round_id, f.mode] for f in r.failures] == want["failures"]
    for k in FIELDS:
        got = [digest(x) for x in getattr(r, k)]
        assert len(got) == len(want[k]), k
        bad = [i for i, (a, b) in enumerate(zip(got, want[k])) if a != b]
        assert not bad, f"{k}: rows {bad[:5]} differ"


def test_played_rounds_give_the_frozen_drift_rows():
    rounds = load("drift_played")
    args = [(h, p, tuple(s), g, [(bytes.fromhex(m), seat, t) for m, seat, t in moves])
            for h, p, s, g, moves in (r["input"] for r in rounds)]
    for i, ((rows, outcome), want) in enumerate(zip(rs.drift_replay(args), rounds)):
        assert canon(rows) == want["rows"], f"round {i}"
        assert canon(outcome) == want["outcome"], f"round {i}"


def test_human_rounds_give_the_frozen_drift_rows():
    want = load("drift_human")
    seen = 0
    for path in sorted(BSW.glob("*.tch")):
        game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
        for parsed, start in rounds_with_start_scores(game):
            key = f"{path.stem}/{parsed.round_index}"
            try:
                inp = round_input(parsed, start)
            except ValueError:
                assert key not in want
                continue
            got = rs.drift_bsw([(inp, [_bits(h) for h in parsed.pre_deal_hands], tuple(parsed.ergebnis),
                                 sum(1 << s for s in parsed.tichu_callers))])[0]
            if want[key] is None:
                assert got is None, key
            else:
                assert canon(got[0]) == want[key]["rows"], key
                assert canon(got[1]) == want[key]["outcome"], key
            seen += 1
    assert seen == len(want)

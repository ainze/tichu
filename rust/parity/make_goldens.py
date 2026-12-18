"""Freeze the Python engine's answers for the tests that outlive it (ADR-0050
phase 6): the consolidated BSW build of the 9 fixture games, and the Behavioral
Drift Benchmark rows of played and human Rounds. Each answer is written only
after Rust was checked to give the same one. Needs the Python engine, so it
runs from the git tag pre-phase-6 and later.

    python rust/parity/make_goldens.py
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "rust"), str(ROOT / "tests"), str(ROOT / "rust" / "parity")]

import tichu_rust  # noqa: E402
from goldens import canon, digest, save  # noqa: E402
from test_bsw_bundle import TASKS, compare  # noqa: E402
from test_drift_rust import Wild, _python_round, _same, _same_outcome  # noqa: E402
from tichu_eval.drift_human import record_human_round  # noqa: E402
from tichu_eval.full_position_pool import generate_full_position_pool  # noqa: E402
from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.records import rounds_with_start_scores  # noqa: E402
from tichu_training.bsw.rust_replay import _bits, round_input  # noqa: E402

BSW = ROOT / "tests" / "training" / "bsw" / "data"
FIELDS = ("records", "bc_examples", "call_tichu_examples", "call_grand_examples", "schupfen_examples")


def bundle():
    out = {}
    for path in sorted(BSW.glob("*.tch")):
        game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
        for sfp in (False, True):
            r = compare(game, skip_forced_play=sfp)        # Rust == Python, field by field
            out[f"{path.stem}/{int(sfp)}"] = {
                "rounds": [r.rounds_total, r.rounds_matched],
                "failures": [[f.round_id, f.mode] for f in r.failures],
                **{k: [digest(x) for x in getattr(r, k)] for k in FIELDS},
            }
    save("bundle", out)
    print("bundle", sum(len(v["bc_examples"]) for v in out.values()), "bc rows")


def drift_played(n_seeds=4, per_seed=40):
    rs = tichu_rust.load()
    rounds = []
    for seed in range(n_seeds):
        for i, pos in enumerate(generate_full_position_pool(seed=1000 + seed, n=per_seed)):
            agents = tuple(Wild(seed * 1000 + i * 4 + s) for s in range(4))
            rows, outcome, arg = _python_round(pos, agents)
            ru_rows, ru_outcome = rs.drift_replay([arg])[0]
            assert len(rows) == len(ru_rows)
            for a, b in zip(rows, ru_rows):
                _same(a, b, f"seed {seed} round {i}")
            _same_outcome(outcome, ru_outcome, f"seed {seed} round {i}")
            hands, prefixes, scores, grand, moves = arg
            rounds.append({"input": [hands, prefixes, list(scores), grand,
                                     [[m.hex(), s, t] for m, s, t in moves]],
                           "rows": canon(ru_rows), "outcome": canon(ru_outcome)})
    save("drift_played", rounds)
    print("drift_played", len(rounds), "Rounds")


def drift_human():
    rs = tichu_rust.load()
    out = {}
    for path in sorted(BSW.glob("*.tch")):
        game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
        for parsed, start in rounds_with_start_scores(game):
            logs = record_human_round(parsed, deal=0, game=game.game_id, subject_teams=(0,),
                                      start_scores=start)
            try:
                inp = round_input(parsed, start)
            except ValueError:
                continue
            got = rs.drift_bsw([(inp, [_bits(h) for h in parsed.pre_deal_hands], tuple(parsed.ergebnis),
                                 sum(1 << s for s in parsed.tichu_callers))])[0]
            assert (logs is None) == (got is None)
            if got is not None:
                for a, b in zip(logs[0].decisions, got[0]):
                    _same(a, b, f"{path.stem} round {parsed.round_index}")
                _same_outcome(logs[0].round, got[1], f"{path.stem} round {parsed.round_index}")
            out[f"{path.stem}/{parsed.round_index}"] = None if got is None else {
                "rows": canon(got[0]), "outcome": canon(got[1])}
    save("drift_human", out)
    print("drift_human", len(out), "Rounds")


if __name__ == "__main__":
    bundle()
    drift_played()
    drift_human()

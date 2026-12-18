"""`parse_bsw --engine rust` (ADR-0050 phase 6) writes what the Python replay
writes: the same parquet records, the same Rounds refused, and row for row the
same bc, Grand Tichu, Tichu and Schupfen training rows."""
from pathlib import Path

import numpy as np
import pytest

import tichu_rust

try:
    tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.to_parquet import _process_game  # noqa: E402

DATA = Path(__file__).parents[1] / "training" / "bsw" / "data"
TASKS = frozenset({"bc", "calls", "schupfen"})


def _same(a, b, what):
    assert type(a) is type(b), what
    for k, va in vars(a).items():
        vb = getattr(b, k)
        if isinstance(va, np.ndarray):
            assert va.dtype == vb.dtype and np.array_equal(va, vb), f"{what}.{k}"
        else:
            assert va == vb, f"{what}.{k}: {va!r} != {vb!r}"


def compare(game, *, skip_forced_play):
    kw = dict(skill_lookup={}, recency_cutoff_game_id=0, recency_weight=1.0,
              bundle_tasks=TASKS, skip_forced_play=skip_forced_play)
    py = _process_game(game, engine="python", **kw)
    rs = _process_game(game, engine="rust", **kw)
    assert (rs.rounds_total, rs.rounds_matched) == (py.rounds_total, py.rounds_matched)
    assert [(f.round_id, f.mode) for f in rs.failures] == [(f.round_id, f.mode) for f in py.failures]
    for name in ("records", "bc_examples", "call_tichu_examples", "call_grand_examples",
                 "schupfen_examples"):
        a, b = getattr(py, name), getattr(rs, name)
        assert len(a) == len(b), name
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{name}[{i}]")
    return py


@pytest.mark.parametrize("path", sorted(DATA.glob("*.tch")), ids=lambda p: p.stem)
@pytest.mark.parametrize("skip_forced_play", [False, True])
def test_fixture_games_give_the_same_rows(path, skip_forced_play):
    game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
    py = compare(game, skip_forced_play=skip_forced_play)
    assert py.records and py.schupfen_examples and py.call_grand_examples

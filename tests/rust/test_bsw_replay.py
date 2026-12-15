"""The BSW replay on the Rust engine (ADR-0050 phase 5) turns every recorded
Round into the same training rows as the Python replay: same Rounds refused,
same final scores, and row for row the same decision type, seat, target,
Feature Vector and legal mask."""
from pathlib import Path

import numpy as np
import pytest

import tichu_rust

try:
    tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from tichu_engine.state import DragonGivePending  # noqa: E402
from tichu_training.action_space import bc_target_for_concrete, legal_mask  # noqa: E402
from tichu_training.bc.dataset import _KIND_TO_DECISION_TYPE  # noqa: E402
from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.replay import replay_game  # noqa: E402
from tichu_training.bsw.rust_replay import bc_rows, replay_game_rust  # noqa: E402
from tichu_training.featurizer import featurize  # noqa: E402

DATA = Path(__file__).parents[1] / "training" / "bsw" / "data"


def python_rows(rep, skip_forced_play):
    """`ParquetBCDataset`'s row loop, without the per-game fields."""
    for (pa, concrete), pre, cached in zip(rep.decisions, rep.pre_decision_states,
                                           rep.legal_actions_at):
        if pre is None:
            continue
        dt = _KIND_TO_DECISION_TYPE.get(pa.kind)
        if dt is None or not 0 <= pa.player < 4:
            continue
        try:
            if dt == "dragon_assignment":
                if not isinstance(pre.public.pending_decision, DragonGivePending):
                    continue
                t = bc_target_for_concrete(dt, concrete, winner_seat=pre.public.pending_decision.winner)
            else:
                t = bc_target_for_concrete(dt, concrete)
        except ValueError:
            continue
        m = legal_mask(dt, pre, pa.player, cached_actions=cached)
        if skip_forced_play and dt == "play" and int(m.sum()) == 1:
            continue
        if not m[t]:
            continue
        yield dt, pa.player, featurize(pre.private_view(pa.player)), t, m


def assert_same_rows(game, skip_forced_play=False):
    py = list(replay_game(game))
    ru = list(replay_game_rust(game))
    assert len(py) == len(ru)
    rows = 0
    for (pr, start, rep), (pr2, start2, res) in zip(py, ru):
        assert pr is pr2 and start == start2
        assert (rep.final_state is not None) == isinstance(res, dict), (pr.round_index, rep.illegal_reason, res)
        if rep.final_state is None:
            continue
        assert tuple(rep.final_state.public.scores) == tuple(res["scores"])
        a = list(python_rows(rep, skip_forced_play))
        b = list(bc_rows(res, skip_forced_play=skip_forced_play))
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert x[0] == y[0] and x[1] == y[1] and x[3] == y[3]
            np.testing.assert_array_equal(x[2], y[2])
            np.testing.assert_array_equal(x[4], y[4])
        rows += len(a)
    return rows


@pytest.mark.parametrize("path", sorted(DATA.glob("*.tch")), ids=lambda p: p.stem)
def test_rust_replay_rows_equal_python(path):
    game = parse_tch(path.read_text(encoding="utf-8", errors="replace"), game_id=path.stem)
    assert assert_same_rows(game) > 0
    assert_same_rows(game, skip_forced_play=True)


def test_a_bad_round_is_refused_not_raised():
    import tichu_rust as tr
    rs = tr.load()
    hands = [sum(1 << c for c in range(s * 14, s * 14 + 14)) for s in range(4)]
    # The first submission passes a card seat 0 does not hold.
    out = rs.replay_bsw([(hands, (0, 0), 0, 0, [(55, 1, 2)], [])])
    assert isinstance(out[0], str) and "exchange" in out[0]
    with pytest.raises(ValueError):
        rs.replay_bsw([(hands, (0, 0), 0, 0, [], [(9, 0, 0, 0)])])

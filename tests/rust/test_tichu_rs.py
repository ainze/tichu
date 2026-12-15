"""The Rust engine module (ADR-0050 phase 1): it loads, refuses a stale build, and
plays the same Rounds as the Python engine, step by step.

Skipped when the module is not built (`python scripts/build_rust.py`); CI builds it.
"""
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:  # not built, or built from other source
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

sys.path.insert(0, str(tichu_rust.RUST_DIR / "parity"))
import trace  # noqa: E402  (rust/parity/trace.py: the shared action format)

from tichu_engine.bomb_windows import BombWindows  # noqa: E402
from tichu_engine.legality import Pass, legal_actions_for  # noqa: E402
from tichu_engine.state import SchupfenPending, schupfen_start_state  # noqa: E402
from tichu_eval.play_full import _with_callers  # noqa: E402
from tichu_training.featurizer import featurize  # noqa: E402


def test_versions_match_python():
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    assert rs.FEATURES == FEATURIZER_OUTPUT_DIM


def test_a_stale_build_is_refused(monkeypatch):
    monkeypatch.setattr(tichu_rust, "source_hash", lambda *a: "0" * 16)
    with pytest.raises(tichu_rust.StaleBuild):
        tichu_rust.load()


def test_bad_hands_and_illegal_actions_raise():
    with pytest.raises(ValueError):
        rs.Round([1, 2, 3, 4])
    hands = trace.deal(random.Random(0))
    r = rs.Round([trace.bits(h) for h in hands])
    with pytest.raises(ValueError):
        r.apply(b"\x00" * 3)
    # Schupfen: a card the seat does not hold.
    seat, _ = r.next_actor()
    other_hand = trace.bits(hands[(seat + 1) % 4])
    other = (other_hand & -other_hand).bit_length() - 1  # its lowest card slot
    with pytest.raises(ValueError):
        r.apply(bytes([11, other, other, other]) + b"\0" * 10)


@pytest.mark.parametrize("seed", range(40))
def test_plays_the_same_round_as_python(seed):
    rng = random.Random(seed)
    hands = trace.deal(rng)
    scores = (rng.randrange(-40, 200) * 5, rng.randrange(-40, 200) * 5)
    grand = frozenset(s for s in range(4) if rng.random() < 0.1)
    state = schupfen_start_state(hands, grand_tichu_callers=grand, start_scores=scores)
    r = rs.Round([trace.bits(h) for h in hands], scores, trace.seats(grand))
    windows, callers, asked, done = BombWindows(), set(), set(grand), False
    while not done:
        actor, in_window = windows.next_actor(state)
        assert r.next_actor() == (actor, in_window)
        private, pending = state.private_view(actor), state.public.pending_decision
        legal = [] if isinstance(pending, SchupfenPending) else list(legal_actions_for(private))
        assert sorted(r.legal()) == sorted(trace.encode(a) for a in legal)
        action = trace.random_move(rng, private, legal)
        if pending is None and not isinstance(action, Pass) and actor not in asked:
            asked.add(actor)
            if rng.random() < 0.15:
                callers.add(actor)
                state = _with_callers(state, tichu=frozenset(callers))
                private = state.private_view(actor)
                r.call_tichu(actor)
        np.testing.assert_array_equal(r.features(actor), featurize(private))
        state, done, _ = windows.apply(state, action, actor, in_window)
        assert r.apply(trace.encode(action)) == done
        assert r.checksum() == zlib.crc32(trace.state_bytes(state))
    assert r.done
    with pytest.raises(ValueError):
        r.apply(trace.encode(Pass()))

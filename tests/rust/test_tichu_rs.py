"""The Rust engine module (ADR-0050): it loads, refuses a stale build, rejects bad
input and plays random Rounds to the end. Rule fixtures live in rust/core/tests.

Skipped when the module is not built (`python scripts/build_rust.py`); CI builds it.
"""
import random

import numpy as np
import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:  # not built, or built from other source
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)


def _deal(rng):
    deck = list(range(56))
    rng.shuffle(deck)
    return [sum(1 << c for c in deck[s * 14:(s + 1) * 14]) for s in range(4)]


def _slots(bits):
    return [c for c in range(56) if bits >> c & 1]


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
    hands = _deal(random.Random(0))
    r = rs.Round(hands)
    with pytest.raises(ValueError):
        r.apply(b"\x00" * 3)
    # Schupfen: a card the seat does not hold.
    seat, _ = r.next_actor()
    other = _slots(hands[(seat + 1) % 4])[0]
    with pytest.raises(ValueError):
        r.apply(bytes([11, other, other, other]) + b"\0" * 10)


@pytest.mark.parametrize("seed", range(20))
def test_random_rounds_finish_with_whole_scores(seed):
    rng = random.Random(seed)
    start = (rng.randrange(-40, 200) * 5, rng.randrange(-40, 200) * 5)
    r = rs.Round(_deal(rng), start)
    done = False
    while not done:
        seat, _ = r.next_actor()
        legal = r.legal()
        if legal:
            action = rng.choice(legal)
        else:  # Schupfen: three cards of the seat's own hand
            action = bytes([11, *rng.sample(_slots(r.hands[seat]), 3)]) + b"\0" * 10
        assert r.features(seat).shape == (rs.FEATURES,)
        assert np.isfinite(r.features(seat)).all()
        done = r.apply(action)
    assert r.done
    gained = [r.scores[t] - start[t] for t in (0, 1)]
    assert all(g % 5 == 0 for g in gained)
    with pytest.raises(ValueError):
        r.apply(legal[0] if legal else b"\0")

"""`tichu_rs.Table` (ADR-0050 phase 3): many Rounds answered in batches.

Random logits stand in for the nets; every Round must finish with whole scores.
"""
import random

import numpy as np
import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

WIDTH = {"grand": 2, "tichu": 2, "schupfen": 168}


def _deal(rng):
    deck = list(range(56))
    rng.shuffle(deck)
    hands = [deck[s * 14:(s + 1) * 14] for s in range(4)]
    bits = lambda cards: sum(1 << c for c in cards)  # noqa: E731
    return [bits(h) for h in hands], [bits(h[:8]) for h in hands]


def _play(n, seed):
    rng, np_rng = random.Random(seed), np.random.default_rng(seed)
    deals = [_deal(rng) for _ in range(n)]
    scores = [(rng.randrange(-40, 200) * 5, rng.randrange(-40, 200) * 5) for _ in range(n)]
    agents = [(0, 1, 0, 1)] * n
    t = rs.Table([d[0] for d in deals], [d[1] for d in deals], scores, agents)
    rounds_seen = set()
    while asks := t.asks():
        answers = []
        for net, agent, rounds, x, mask in asks:
            assert x.shape == (len(rounds), rs.FEATURES)
            rounds_seen.update(rounds.tolist())
            b = len(rounds)
            if net == "policy":
                assert mask.shape == (b, rs.PLAY_ACTIONS)
                answers.append(tuple(np_rng.normal(size=(b, k)).astype(np.float32)
                                     for k in (rs.PLAY_ACTIONS, 14, 2)))
            else:
                assert mask is None
                answers.append(np_rng.normal(size=(b, WIDTH[net])).astype(np.float32))
        t.answer(answers)
    assert t.unfinished() == 0
    return t, deals, scores


def test_every_round_finishes_with_whole_scores():
    t, deals, scores = _play(60, seed=3)
    out = t.outcomes()
    assert out.shape == (60, 4)
    for i in range(60):
        assert all(v % 5 == 0 for v in out[i, :2])
        assert all(v % 100 == 0 for v in out[i, 2:])
        assert t.log(i)


def test_answers_must_match_the_asks():
    assert rs.Table([], [], [], []).asks() == []
    rng = random.Random(1)
    d = _deal(rng)
    t = rs.Table([d[0]], [d[1]], [(0, 0)], [(0, 0, 0, 0)])
    asks = t.asks()
    with pytest.raises(ValueError):
        t.answer([])
    with pytest.raises(ValueError):
        t.answer([np.full((1, 2), np.nan, dtype=np.float32)])
    assert asks[0][0] == "grand"


def test_bad_deals_are_refused():
    rng = random.Random(2)
    h, p = _deal(rng)
    with pytest.raises(ValueError):
        rs.Table([h], [[x >> 1 for x in p]], [(0, 0)], [(0, 1, 0, 1)])
    with pytest.raises(ValueError):
        rs.Table([h, h], [p], [(0, 0)], [(0, 1, 0, 1)])


def test_the_gate_plays_through_rust(monkeypatch):
    """`greedy_pair_margins` goes to `play_positions_rust`; an opponent of an
    older featurizer generation is refused."""
    import tichu_eval.rust_match as rm
    from tichu_training.ppo import greedy_gate

    calls = []
    monkeypatch.setattr(rm, "load_match_nets", lambda **kw: kw["checkpoint_path"])
    monkeypatch.setattr(rm, "play_positions_rust",
                        lambda a, b, pos, **kw: calls.append((a, b)) or (np.zeros(2), np.zeros(2)))
    kw = dict(checkpoint_path="L", schupfen_path="s", tichu_call_path="t", grand_call_path="g")
    greedy_gate.greedy_pair_margins(kw, {**kw, "checkpoint_path": "O"}, [None], skill_decile=9)
    assert calls == [("L", "O")]
    with pytest.raises(ValueError, match="v7"):
        greedy_gate.greedy_pair_margins(kw, kw, [None], skill_decile=9, opp_featurizer_version="v7")

"""`tichu_rs.Table` (ADR-0050 phase 3): many Rounds answered in batches.

Random logits stand in for the nets; each Round's log is then replayed through
the Python engine, which must accept every move and score the Round the same.
"""
import random
import sys

import numpy as np
import pytest

import tichu_rust

try:
    rs = tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

sys.path.insert(0, str(tichu_rust.RUST_DIR / "parity"))
import trace  # noqa: E402

from tichu_engine.bomb_windows import BombWindows  # noqa: E402
from tichu_engine.legality import SchupfenPass, legal_actions_for  # noqa: E402
from tichu_engine.state import SchupfenPending, schupfen_start_state  # noqa: E402
from tichu_eval.play_full import _with_callers  # noqa: E402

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


def _replay(log, hands, scores):
    """The Round of `log` through the Python engine; returns its score change."""
    from tichu_engine.card_slots import slot_to_card
    cards = [frozenset(slot_to_card(c) for c in range(56) if h >> c & 1) for h in hands]
    grand = frozenset(e[0] for e in log if len(e) == 3 and e[1] == "grand" and e[2])
    state = schupfen_start_state(tuple(cards), grand_tichu_callers=grand, start_scores=scores)
    windows, callers, done = BombWindows(), set(), False
    moves = [e for e in log if len(e) == 2 or e[1] == "tichu"]
    for entry in moves:
        assert not done
        if len(entry) == 3:
            if entry[2]:
                callers.add(entry[0])
                state = _with_callers(state, tichu=frozenset(callers))
            continue
        seat, code = entry
        actor, in_window = windows.next_actor(state)
        assert actor == seat
        private = state.private_view(actor)
        if isinstance(state.public.pending_decision, SchupfenPending):
            action = SchupfenPass(*(slot_to_card(c) for c in code[1:4]))
        else:
            by_code = {trace.encode(a): a for a in legal_actions_for(private)}
            assert code in by_code, "Rust played a move Python thinks illegal"
            action = by_code[code]
        state, done, _ = windows.apply(state, action, actor, in_window)
    assert done
    s = state.public.scores
    return s[0] - scores[0], s[1] - scores[1]


def test_every_round_finishes_and_python_scores_it_the_same():
    t, deals, scores = _play(60, seed=3)
    out = t.outcomes()
    assert out.shape == (60, 4)
    for i in range(60):
        assert tuple(out[i, :2]) == _replay(t.log(i), deals[i][0], scores[i])
        assert all(v % 100 == 0 for v in out[i, 2:])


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


def test_the_gate_plays_through_rust_when_asked(tmp_path, monkeypatch):
    """`greedy_pair_margins(engine="rust")` goes to `play_positions_rust`; an
    opponent of an older featurizer generation stays on the Python path."""
    import tichu_eval.rust_match as rm
    from tichu_training.ppo import greedy_gate

    calls = []
    monkeypatch.setattr(rm, "load_match_nets", lambda **kw: kw["checkpoint_path"])
    monkeypatch.setattr(rm, "play_positions_rust",
                        lambda a, b, pos, **kw: calls.append((a, b)) or (np.zeros(2), np.zeros(2)))
    kw = dict(checkpoint_path="L", schupfen_path="s", tichu_call_path="t", grand_call_path="g")
    greedy_gate.greedy_pair_margins(kw, {**kw, "checkpoint_path": "O"}, [None],
                                    skill_decile=9, engine="rust")
    assert calls == [("L", "O")]
    monkeypatch.setattr(greedy_gate, "collect_pair_deltas",
                        lambda *a, **k: calls.append("python") or (np.zeros(2), np.zeros(2)))
    greedy_gate.greedy_pair_margins(kw, kw, [None], skill_decile=9, engine="rust",
                                    opp_featurizer_version="v7")
    assert calls[-1] == "python"

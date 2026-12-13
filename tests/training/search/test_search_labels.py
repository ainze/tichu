"""Per-world search labels: they must equal a serial search, and the stability
numbers must not reward a pick with the luck that selected it."""

import pathlib
import random

import numpy as np
import pytest

from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_training.search.search_labels import block_picks, emit_search_labels, stability

EXPORT = pathlib.Path(r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter26496")


def _table(*alternatives):
    """values[1, c, w] with candidate 0 at zero."""
    rows = [np.zeros(len(alternatives[0])), *map(np.asarray, alternatives)]
    return np.stack(rows)[None].astype(np.float32)


def test_blocks_are_independent_searches_under_the_override_rule():
    good = [50, 51, 49, 50, 0, 0, 0, 0]
    assert block_picks(_table(good), 4).tolist() == [[1, 0]]


def test_fresh_gain_is_measured_off_the_worlds_that_picked_the_move():
    lucky = [50, 51, 49, 50, -30, -30, -30, -30]
    s = stability(_table(lucky), 4)
    assert s["overrides"] == 1 and s["repeat_rate"] == 0.0
    assert s["gain_seen"] == pytest.approx(50.0)
    assert s["gain_fresh"] == pytest.approx(-30.0)
    assert s["gain_fresh_per_decision"] == pytest.approx(-15.0)


def test_a_real_edge_repeats_and_keeps_its_gain():
    s = stability(_table([40, 41, 39, 40] * 2), 4)
    assert s["override_rate"] == 1.0 and s["repeat_rate"] == 1.0
    assert s["gain_fresh"] == pytest.approx(40.0)


def test_padded_candidates_are_never_picked():
    values = _table([0.0] * 8, [np.nan] * 8)
    assert (block_picks(values, 4) == 0).all()


def test_pure_noise_has_no_fresh_gain():
    rng = np.random.default_rng(0)
    values = rng.normal(0, 60, size=(4000, 3, 32)).astype(np.float32)
    s = stability(values, 8)
    assert s["overrides"] > 50 and s["gain_seen"] > 40
    assert abs(s["gain_fresh"]) < 6


def test_lockstep_labels_equal_a_serial_search_of_the_same_worlds():
    """Needs a real MLAgent, so it runs only where the export is on disk."""
    if not EXPORT.exists():
        pytest.skip("champion export not on disk")
    from tichu_engine.legality import legal_actions_for
    from tichu_eval.play_full import play_full_round
    from tichu_training.ppo.pmcpa import build_export_agent
    from tichu_training.search.value_search import ValueSearchAgent

    agent = build_export_agent(export_dir=EXPORT)
    positions = generate_full_position_pool(seed=7, n=2)
    items = emit_search_labels(agent, positions, seed=5, worlds=3, top_k=2, decisions=2,
                               concurrency=16)
    assert items
    for d, position in enumerate(positions):
        seen = []
        play_full_round([agent] * 4, position.state, position.grand_prefixes,
                        state_observer=lambda s, g, a: seen.append((s, g, a)))
        rng = random.Random(f"5:{d}")
        turns = [i for i, (s, g, _a) in enumerate(seen)
                 if len(legal_actions_for(g.private_view(s))) > 1]
        mine = iter([it for it in items if it["deal"] == d])
        for turn in sorted(rng.sample(turns, min(2, len(turns)))):
            seat, gs, chosen = seen[turn]
            view = gs.private_view(seat)
            serial = ValueSearchAgent(agent, None, worlds=3, top_k=2, depth=None,
                                      sampler="uniform")
            serial._rng = rng
            from tichu_training.search.blunder_miner import candidate_alternatives
            cands = [chosen, *candidate_alternatives(agent, view, chosen, top_k=2)]
            item = next(mine)
            n = int((item["cand"] >= 0).sum())
            assert n == len(cands)
            np.testing.assert_array_equal(
                item["values"][:n], serial.candidate_values(view, cands))
            assert item["mask"][item["cand"][:n]].all()

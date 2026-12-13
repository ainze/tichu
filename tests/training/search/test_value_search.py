"""Full-State Value + Value Search (test build).

`resume_round` must be the same game as `play_full_round`, or every label and
every search leaf is about a different game. The override rule must not move on
noise — a plain argmax over per-candidate means is what cost piKL 58 a round.
"""

import random

import numpy as np

from tichu_engine.legality import legal_actions_for
from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_eval.play_full import play_full_round
from tichu_ml.rule_agent import RuleAgent
from tichu_training.perfect_info import PERFECT_INFO_DIM
from tichu_training.search.belief_chooser import asked_tichu_from_public
from tichu_training.search.full_state_value import (
    emit_deal,
    resume_round,
    round_totals,
)
from tichu_training.search.value_search import (
    ValueSearchAgent,
    pick_action,
    pick_action_mixed,
)


def _record(agents, position):
    seen = []
    result = play_full_round(
        agents, position.state, position.grand_prefixes,
        state_observer=lambda seat, gs, action: seen.append((seat, gs, action)))
    return result, seen


def test_resuming_from_any_decision_reproduces_the_round():
    agents = [RuleAgent()] * 4
    for position in generate_full_position_pool(seed=11, n=3):
        result, seen = _record(agents, position)
        for seat, gs, action in seen[:: max(1, len(seen) // 8)]:
            state, done = resume_round(
                agents, gs, forced_action=action,
                asked_tichu=asked_tichu_from_public(gs.public))
            assert done
            assert round_totals(state.public.scores,
                                position.state.public.scores) == result.total


def test_depth_zero_stops_at_the_next_recorded_decision():
    agents = [RuleAgent()] * 4
    position = generate_full_position_pool(seed=5, n=1)[0]
    _result, seen = _record(agents, position)
    for (seat, gs, action), (_s, next_gs, _a) in zip(seen, seen[1:]):
        state, done = resume_round(
            agents, gs, forced_action=action,
            asked_tichu=asked_tichu_from_public(gs.public), max_play_decisions=0)
        assert not done
        assert state.hands == next_gs.hands
        assert state.public.current_player == next_gs.public.current_player


def test_emit_deal_labels_are_exact_and_the_pair_points_at_its_rows():
    agents = [RuleAgent()] * 4
    position = generate_full_position_pool(seed=21, n=1)[0]
    result, _seen = _record(agents, position)
    out = emit_deal(agents, position, random.Random(0), rows_per_traj=6)
    rows, pair = out["rows"], out["pair"]
    assert rows and all(r[0].shape == (PERFECT_INFO_DIM,) for r in rows)
    spread = abs(result.total[0] - result.total[1]) / 100.0
    assert all(abs(abs(r[1]) - spread) < 1e-6 for r in rows if r[2] == 0)
    assert pair is not None
    for key in ("base_row", "alt_row"):
        assert -1 <= pair[key] < len(rows)
    if pair["alt_row"] >= 0:
        assert rows[pair["alt_row"]][2] == 1
        assert abs(rows[pair["alt_row"]][1] - pair["alt_sign"] * pair["z_alt"]) < 1e-6


def test_policy_choice_stands_unless_an_alternative_clears_both_bars():
    base = np.linspace(-80.0, 80.0, 20)
    lottery = np.full(20, -10.0)
    lottery[0] = 790.0  # mean +30, carried by one world
    values = np.stack([
        base,
        base + 3.0 + (np.arange(20) % 2),  # solid but tiny
        base + lottery,                    # big mean, not solid
    ])
    assert pick_action(values, delta_threshold=10.0, t_threshold=2.5) == 0


def test_the_best_clearing_alternative_is_played():
    base = np.zeros(20)
    values = np.stack([base, base + 15.0 + np.arange(20) % 3, base + 40.0 + np.arange(20) % 5])
    assert pick_action(values, delta_threshold=10.0, t_threshold=2.5) == 2


def test_emit_siblings_labels_each_candidate_with_its_own_exact_outcome():
    from tichu_training.search.full_state_value import emit_siblings

    agents = [RuleAgent()] * 4
    position = generate_full_position_pool(seed=21, n=1)[0]
    result, _seen = _record(agents, position)
    out = emit_siblings(agents, position, random.Random(0), decisions=3, top_k=2, plies=3)
    rows, cands = out["rows"], out["cands"]
    assert cands and rows
    spread = abs(result.total[0] - result.total[1]) / 100.0
    zd = {(d, c): z for d, c, z, _n, _p in cands}
    assert all(abs(abs(z) - spread) < 1e-6 for (d, c), z in zd.items() if c == 0)
    for feats, z, d, c, ply, sign, _ph in rows:
        assert feats.shape == (PERFECT_INFO_DIM,) and 0 <= ply < 3
        assert abs(z - sign * zd[(d, c)]) < 1e-6
    assert sum(n for _d, _c, _z, n, _p in cands) == len(rows)


def test_decision_targets_score_the_chosen_move_with_the_round_it_led_to():
    """Runs only where the champion export is on disk (it needs a real MLAgent
    for the policy's own inputs and action indices)."""
    import pathlib

    import pytest

    export = pathlib.Path(r"C:\workbench\tichu\data\runs\cotrain_v7_gated\export\iter_15360")
    if not export.exists():
        pytest.skip("champion export not on disk")
    from tichu_training.ppo.pmcpa import build_export_agent
    from tichu_training.search.search_distill import emit_decision_targets

    # The champion is a v7 export: it plays in the v8 process through the frozen
    # v7 featurizer (ADR-0046 point 9).
    from tichu_training import featurizer_v7_frozen

    agent = build_export_agent(export_dir=export, featurizer=featurizer_v7_frozen)
    position = generate_full_position_pool(seed=4, n=1)[0]
    result, _seen = _record([agent] * 4, position)
    items = emit_decision_targets(agent, position, random.Random(0), decisions=3, top_k=3)
    assert items
    spread = abs(result.total[0] - result.total[1]) / 100.0
    for item in items:
        n = int((item["cand"] >= 0).sum())
        assert n >= 2 and len(set(item["cand"][:n].tolist())) == n
        assert all(item["mask"][item["cand"][:n]])
        assert abs(abs(item["q"][0]) - spread) < 1e-6
        assert np.isfinite(item["q"][:n]).all() and np.isnan(item["q"][n:]).all()


class _ConstantValue:
    def predict(self, features):
        return np.zeros(len(features))


def test_an_uninformative_value_net_leaves_play_unchanged():
    """With a flat value net no alternative can clear the bar on leaf scores
    alone, and exact terminal outcomes still flow through."""
    policy = RuleAgent()
    agent = ValueSearchAgent(policy, _ConstantValue(), worlds=4, top_k=2, depth=0,
                             delta_threshold=10.0, t_threshold=2.5)
    position = generate_full_position_pool(seed=3, n=1)[0]
    _result, seen = _record([policy] * 4, position)
    checked = 0
    for seat, gs, action in seen:
        view = gs.private_view(seat)
        if len(legal_actions_for(view)) > 1 and len(gs.hands[seat]) > 6:
            assert agent.act(view) == action
            checked += 1
            if checked == 5:
                break
    assert checked


def test_mixed_rule_lets_value_break_policy_ties_but_not_overrule_a_strong_preference():
    values = np.stack([np.zeros(20), np.full(20, 30.0)])
    assert pick_action_mixed(values, np.log([0.5, 0.4]), tau=50.0) == 1
    assert pick_action_mixed(values, np.log([0.9, 0.05]), tau=50.0) == 0


def _first_decisions(seen):
    first = {}
    for seat, gs, _action in seen:
        first.setdefault(seat, gs)
    return first


def test_oracle_world_is_the_true_deal_at_every_later_decision():
    policy = RuleAgent()
    agent = ValueSearchAgent(policy, None, depth=None, sampler="oracle")
    position = generate_full_position_pool(seed=8, n=1)[0]
    _result, seen = _record([policy] * 4, position)
    first = _first_decisions(seen)
    agent.on_round_start_oracle(first[3])  # any seat's first decision works
    for seat, gs, _action in seen:
        world = agent._true_world(gs.private_view(seat))
        assert world.hands == gs.hands
        assert world.schupfen_received == gs.schupfen_received


def test_oracle_and_uniform_search_play_a_full_round():
    policy = RuleAgent()
    position = generate_full_position_pool(seed=9, n=1)[0]
    for sampler, worlds in (("oracle", 1), ("uniform", 2), ("legacy", 2)):
        agent = ValueSearchAgent(policy, None, depth=None, worlds=worlds, top_k=2,
                                 mix_tau=None, sampler=sampler)
        result = play_full_round([agent, policy, agent, policy], position.state,
                                 position.grand_prefixes)
        assert agent.decisions > 0, sampler
        assert result.total is not None


def test_unknown_sampler_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        ValueSearchAgent(RuleAgent(), None, depth=None, sampler="belief")


def test_resume_reproduces_rounds_played_by_the_v8_champion():
    """`resume_round` must be the real game for the served net too (out-of-turn
    bombs, the closing-pass window, Dragon give, Tichu calls), not just for
    RuleAgent, or every exact-playout search value is about another game."""
    import pathlib

    import pytest

    export = pathlib.Path(r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter9728")
    if not export.exists():
        pytest.skip("v8 export not on disk")
    from tichu_training.ppo.pmcpa import build_export_agent

    agent = build_export_agent(export_dir=export)
    agents = [agent] * 4
    for position in generate_full_position_pool(seed=31, n=4):
        result, seen = _record(agents, position)
        for seat, gs, action in seen:
            state, done = resume_round(
                agents, gs, forced_action=action,
                asked_tichu=asked_tichu_from_public(gs.public))
            assert done
            assert round_totals(state.public.scores,
                                position.state.public.scores) == result.total


def test_partial_oracle_reveals_dragon_phoenix_and_ace_counts_only():
    from tichu_engine.cards import DRAGON, PHOENIX, Card

    policy = RuleAgent()
    agent = ValueSearchAgent(policy, None, depth=None, worlds=6, sampler="partial")
    position = generate_full_position_pool(seed=8, n=1)[0]
    _result, seen = _record([policy] * 4, position)
    agent.on_round_start_oracle(seen[0][1])
    special = lambda c: c in (DRAGON, PHOENIX)
    ace = lambda c: isinstance(c, Card) and c.rank == 14
    suits_vary = False
    for seat, gs, _action in seen[::5]:
        layouts = set()
        for world in agent._sample_worlds(gs.private_view(seat)):
            for s in range(4):
                assert {c for c in world.hands[s] if special(c)} == \
                    {c for c in gs.hands[s] if special(c)}
                assert sum(map(ace, world.hands[s])) == sum(map(ace, gs.hands[s]))
            layouts.add(tuple(frozenset(c for c in world.hands[s] if ace(c))
                              for s in range(4)))
        suits_vary |= len(layouts) > 1
    assert suits_vary  # which Ace sits where is not revealed

def test_batched_search_scores_every_play_out_like_a_serial_search():
    """Needs a real MLAgent, so it runs only where the export is on disk."""
    import pathlib

    import pytest

    export = pathlib.Path(r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter26496")
    if not export.exists():
        pytest.skip("champion export not on disk")
    from tichu_training.ppo.pmcpa import build_export_agent

    policy = build_export_agent(export_dir=export)
    search = dict(worlds=4, top_k=2, depth=None, sampler="uniform", seed=3)
    serial = ValueSearchAgent(policy, None, **search)
    batched = ValueSearchAgent(policy, None, concurrency=16, **search)
    position = generate_full_position_pool(seed=6, n=1)[0]
    _result, seen = _record([policy] * 4, position)
    open_turns = [(s, gs, a) for s, gs, a in seen
                  if len(legal_actions_for(gs.private_view(s))) > 1]
    for seat, gs, chosen in open_turns[::5]:
        view = gs.private_view(seat)
        others = [a for a in legal_actions_for(view) if a != chosen][:2]
        one = serial.candidate_values(view, [chosen, *others])
        many = batched.candidate_values(view, [chosen, *others])
        assert np.array_equal(one, many)


def test_compressed_net_rebuilds_and_searches():
    """Needs a real export on disk (see above)."""
    import pathlib

    import pytest
    import torch

    export = pathlib.Path(r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter26496")
    if not export.exists():
        pytest.skip("champion export not on disk")
    from tichu_training.ppo.pmcpa import build_export_agent
    from tichu_training.search.compressed_net import compressed_agent, rebuild_policy

    policy = build_export_agent(export_dir=export)
    rebuilt = rebuild_policy(policy._module, use_legal_mask=policy._uses_legal_mask)
    inputs = (torch.rand(5, rebuilt.trunk.input_proj.in_features - 64 - 1809),
              torch.full((5,), 9), torch.ones(5, 1809))
    for name, logits in policy._module(*inputs).items():
        torch.testing.assert_close(logits, rebuilt(*inputs)[name], atol=1e-4, rtol=1e-4)

    fast = compressed_agent(policy)
    assert fast._module is not policy._module and fast._schupfen is policy._schupfen
    search = ValueSearchAgent(policy, None, field=[fast] * 4, worlds=8, top_k=2, depth=None,
                              sampler="uniform", concurrency=32, stages=(4, 8))
    position = generate_full_position_pool(seed=6, n=1)[0]
    _result, seen = _record([search] + [policy] * 3, position)
    assert search.decisions > 0 and search.playouts > 0


class _ScriptedSearch(ValueSearchAgent):
    """Three candidates with known per-world values, in place of play-outs."""

    def __init__(self, table, **kw):
        super().__init__(RuleAgent(), None, depth=None, sampler="uniform", **kw)
        self.table, self.asked = np.asarray(table, dtype=float), []

    def _sample_worlds(self, private_state):
        return list(range(self._worlds))

    def _play_out(self, private_state, candidates, worlds):
        rows = [self.cands.index(c) for c in candidates]
        self.asked.append((rows, list(worlds)))
        return self.table[np.ix_(rows, worlds)]


def _scripted(table, monkeypatch, **kw):
    import tichu_training.search.value_search as vs

    agent = _ScriptedSearch(table, top_k=2, **kw)
    agent_seat, gs = next(
        (seat, gs) for seat, gs, _a in _record([RuleAgent()] * 4, generate_full_position_pool(seed=6, n=1)[0])[1]
        if gs.public.pending_decision is None
        and len(legal_actions_for(gs.private_view(seat))) > 5)
    ps = gs.private_view(agent_seat)
    chosen = agent._policy.act(ps)
    others = [a for a in legal_actions_for(ps) if a != chosen][:2]
    agent.cands = [chosen, *others]
    monkeypatch.setattr(vs, "candidate_alternatives", lambda *a, **k: others)
    return agent, ps


def test_stages_drop_trailing_alternatives(monkeypatch):
    w = 8
    good = [50 + i % 2 for i in range(w)]
    agent, ps = _scripted([[0] * w, [5] * w, good], monkeypatch, worlds=w, stages=(4, 8))
    assert agent.act(ps) == agent.cands[2]
    assert agent.asked == [([0, 1, 2], [0, 1, 2, 3]), ([0, 2], [4, 5, 6, 7])]


def test_stages_stop_when_nothing_leads(monkeypatch):
    agent, ps = _scripted([[0] * 8, [5] * 8, [-9] * 8], monkeypatch, worlds=8, stages=(4, 8))
    assert agent.act(ps) == agent.cands[0]
    assert len(agent.asked) == 1 and agent.deviations == 0 and agent.decisions == 1


def test_deadline_falls_back_to_the_policy(monkeypatch):
    agent, ps = _scripted([[0] * 8, [99] * 8, [0] * 8], monkeypatch, worlds=8)
    assert agent.act(ps, deadline=0.0) == agent.cands[0]
    assert agent.timed_out and agent.asked == []
    assert agent.act(ps) == agent.cands[1] and not agent.timed_out

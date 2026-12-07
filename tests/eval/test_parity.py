"""Train/serve parity harness (review note 2026-12-05, Step 2).

The harness must be green on the current code AND go red on each train/serve
skew this project has shipped before. Each `test_catches_*` re-plants one of
those bugs by monkeypatch; a harness that stays green there would be vacuous.

Seed 11 (one round, fresh tiny nets) reaches every Decision kind, including an
after-Play and a closing-Pass Bomb Window. Start scores are non-zero so the
round-start `scores` convention is exercised.
"""

import dataclasses

import pytest
import torch

from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_eval.parity import (
    Event,
    check_driver_events,
    check_wire_body,
    run_rollout_parity,
    with_start_scores,
)
from tichu_engine.state import GameState
from tichu_inference.codec import private_state_to_json
from tichu_training.awr.value_baseline import ValueBaseline
from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork
from tichu_training.bc.heads import BCModel
from tichu_training.bc.schupfen_model import SchupfenNetwork
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
from tichu_training.perfect_info import PERFECT_INFO_DIM
from tichu_training.ppo.cotrain import BatchedCoTrainPolicy

_SEEDS = (11,)
_START_SCORES = (350, 520)


def _policy():
    torch.manual_seed(0)
    d = FEATURIZER_OUTPUT_DIM
    return BatchedCoTrainPolicy(
        BCModel(d, skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16,
                head_hidden=16, use_legal_mask=True),
        SchupfenNetwork(d, skill_dim=8, hidden=16),
        TichuCallNetwork(d, skill_dim=8, hidden=16),
        GrandTichuCallNetwork(d, skill_dim=8, hidden=16),
        ValueBaseline(PERFECT_INFO_DIM, hidden=16),
        skill_decile=9, perfect_info=True, generator=torch.Generator().manual_seed(1),
        train_wish=True, train_dragon=True,
    )


def _positions():
    return [p for s in _SEEDS for p in with_start_scores(
        generate_full_position_pool(seed=s, n=1), _START_SCORES)]


def _run():
    return run_rollout_parity(_positions(), _policy())


def test_rollout_matches_the_shadow_engine_and_serving_at_every_decision():
    report = _run()
    assert report.ok, report.summary()
    for kind in ("grand", "schupfen", "tichu", "play", "bomb_window", "wish", "dragon"):
        assert report.counts[kind] > 0, f"no {kind} decision checked: {report.summary()}"
    assert report.closing_windows > 0, report.summary()


def _assert_caught(category: str, kind: str | None = None):
    report = _run()
    hits = [m for m in report.mismatches
            if m.category == category and (kind is None or m.kind == kind)]
    assert hits, f"harness missed a planted {category} bug: {report.summary()}"


def test_catches_a_tichu_call_that_rebuilds_the_state(monkeypatch):
    """S1: `GameState(hands, public)` dropped every seat's Schupfen provenance."""
    import tichu_training.ppo.rollout as rollout

    real = rollout.replace

    def lossy(obj, **kw):
        if isinstance(obj, GameState) and set(kw) == {"public"}:
            return GameState(hands=obj.hands, public=kw["public"])
        return real(obj, **kw)

    monkeypatch.setattr(rollout, "replace", lossy)
    _assert_caught("driver_state")


def test_catches_the_pass_bit_in_the_window_trunk_mask(monkeypatch):
    """S2: the rollout fed the trunk {bombs + Pass} at a Bomb Window."""
    import tichu_training.ppo.policy as policy

    monkeypatch.setattr(policy, "trunk_play_masks", lambda masks, window: masks)
    _assert_caught("net_input", "bomb_window")


def test_catches_a_pinned_schupfen_seat(monkeypatch):
    """The old Schupfen skew: training featurized with `current_player = 0`."""
    real = BatchedCoTrainPolicy.act_schupfen_batch

    def pinned(self, decisions):
        pinned_rows = [
            (seat, dataclasses.replace(ps, public=dataclasses.replace(ps.public, current_player=0)), gs)
            for seat, ps, gs in decisions
        ]
        return real(self, pinned_rows)

    monkeypatch.setattr(BatchedCoTrainPolicy, "act_schupfen_batch", pinned)
    _assert_caught("net_input", "schupfen")


def test_catches_the_trick_starter_sent_as_leader(monkeypatch):
    """The website bug: `trick.leader` carried the trick's starter, not its winner."""
    import tichu_inference.codec as codec

    real = codec.trick_to_json

    def starter_as_leader(trick):
        out = real(trick)
        if trick.plays:
            out["leader"] = trick.plays[0].player
        return out

    monkeypatch.setattr(codec, "trick_to_json", starter_as_leader)
    _assert_caught("net_input")


def test_catches_running_scores_on_the_wire(monkeypatch):
    """#104: the wire's `scores` is the round-start game score, not the running one."""
    import tichu_inference.codec as codec

    real = codec.public_state_to_json

    def running(public):
        out = real(public)
        out["scores"] = list(public.scores)
        return out

    monkeypatch.setattr(codec, "public_state_to_json", running)
    _assert_caught("net_input")


def test_catches_serving_round_local_team_scores(monkeypatch):
    """`team_scores`: serving must feed a v8 net the game score it trained on."""
    import tichu_training.featurizer_versions as fv

    monkeypatch.setattr(fv, "trained_on_round_local_scores", lambda version: True)
    _assert_caught("net_input")


def test_catches_a_grand_state_without_the_start_score(monkeypatch):
    """Found by this harness: the rollout built the Grand state at 0-0."""
    import tichu_training.ppo.rollout as rollout

    real = rollout.grand_tichu_decision_state

    def zero_scores(hands, seat, *, grand_tichu_callers=frozenset(), start_scores=(0, 0)):
        return real(hands, seat, grand_tichu_callers=grand_tichu_callers)

    monkeypatch.setattr(rollout, "grand_tichu_decision_state", zero_scores)
    _assert_caught("driver_state", "grand")


def test_catches_a_skipped_tichu_ask(monkeypatch):
    import tichu_training.ppo.rollout as rollout

    monkeypatch.setattr(rollout, "_maybe_solicit_tichu", lambda *a, **k: None)
    _assert_caught("actor")


def test_play_full_round_matches_the_shadow_engine():
    """The gate / A/B driver, through its decision observer."""
    from tichu_eval.play_full import play_full_round
    from tichu_inference.ml_agent import MLAgent

    pol = _policy()
    agent = MLAgent.from_loaded(
        pol.play_model, schupfen=pol.schupfen_model, tichu_call=pol.call_models["tichu"],
        grand_call=pol.call_models["grand"], uses_legal_mask=True, skill_decile=9)
    kinds = set()
    for pos in with_start_scores(generate_full_position_pool(seed=0, n=6), _START_SCORES):
        events = []
        play_full_round(
            [agent] * 4, pos.state, pos.grand_prefixes,
            decision_observer=lambda seat, kind, state, action: events.append(
                Event(kind, seat, state, action)),
        )
        report, _ = check_driver_events(pos.state, pos.grand_prefixes, events)
        assert report.ok, report.summary()
        kinds |= set(report.counts)
    assert {"grand", "schupfen", "tichu", "play"} <= kinds


# ---- Wire bodies a client sent ----

def _engine_bodies(n_rounds=2):
    from tichu_engine.state import deal_initial_state
    from tichu_engine.engine import step
    from tichu_engine.legality import legal_actions
    import random

    rng = random.Random(0)
    bodies = []
    for seed in range(n_rounds):
        state, done = deal_initial_state(seed=seed), False
        while not done:
            seat = state.public.current_player
            bodies.append(private_state_to_json(state.private_view(seat)))
            action = rng.choice(sorted(legal_actions(state), key=repr))
            state, _, done, _ = step(state, action)
    return bodies


def test_wire_check_is_clean_on_engine_bodies():
    bodies = _engine_bodies()
    assert len(bodies) > 50
    for body in bodies:
        assert check_wire_body(body, strict=False) == [], body


def test_wire_check_flags_starter_as_leader_and_missing_v8_fields():
    body = next(b for b in _engine_bodies() if len(b["public"]["trick"]["plays"]) >= 2
                and b["public"]["trick"]["plays"][0]["player"]
                != b["public"]["trick"]["plays"][-1]["player"])
    body["public"]["trick"]["leader"] = body["public"]["trick"]["plays"][0]["player"]
    del body["schupfen_given"]
    body["schupfen_received"] = [0, 1, 2]
    findings = check_wire_body({"private_state": body})
    assert any("starter-as-leader" in f for f in findings), findings
    assert any(f.startswith("decode") for f in findings), findings

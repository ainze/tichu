"""The Grandmaster tier: served over HTTP, searching in a worker process."""

import concurrent.futures
import dataclasses
import random

import pytest
import torch
from fastapi.testclient import TestClient

from tichu_engine.legality import legal_actions_for
from tichu_engine.state import (
    DragonGivePending,
    MahjongWishPending,
    deal_initial_state,
)
from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_eval.play_full import play_full_round
from tichu_export.torchscript import export_torchscript
from tichu_inference.app import create_app
from tichu_inference.codec import (
    action_to_json,
    private_state_from_json,
    private_state_to_json,
)
from tichu_inference.search_agent import is_searched
from tichu_ml.rule_agent import RuleAgent
from tichu_training.action_space import ACTION_SPACE_SIZE, ACTION_SPACE_VERSION
from tichu_training.bc.heads import BCModel
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM, FEATURIZER_VERSION
from tichu_training.search.determinize import sample_uniform_world


def _policy_artifact(path):
    torch.manual_seed(0)
    model = BCModel(feature_dim=FEATURIZER_OUTPUT_DIM, skill_dim=8, trunk_hidden=32,
                    trunk_depth=2, trunk_out_dim=16, head_hidden=16, use_legal_mask=True)
    export_torchscript(
        model,
        example_inputs=(torch.randn(1, FEATURIZER_OUTPUT_DIM), torch.tensor([9]),
                        torch.ones(1, ACTION_SPACE_SIZE)),
        featurizer_version=FEATURIZER_VERSION, action_space_version=ACTION_SPACE_VERSION,
        output_path=path, use_legal_mask=True)
    return str(path)


def _config(tmp_path, **search):
    checkpoint = _policy_artifact(tmp_path / "policy.pt")
    ml = {"factory": "ml", "checkpoint": checkpoint, "skill_decile": 9}
    return {
        "model_id": "m",
        "agents": {
            "easy": {"factory": "rule"}, "medium": ml, "hard": ml, "master": ml,
            "grandmaster": {**ml, "factory": "search", "worlds": 4, "stages": [2, 4],
                            "time_limit_s": 60, **search},
        },
    }


@pytest.fixture
def serve(tmp_path):
    apps = []

    def start(**search):
        apps.append(create_app(_config(tmp_path, **search)))
        return apps[-1], TestClient(apps[-1])

    yield start
    for app in apps:
        app.state.agent_registry["grandmaster"].close()


def _act(client, ps, difficulty="grandmaster"):
    res = client.post("/act", json={
        "difficulty": difficulty, "private_state": private_state_to_json(ps)})
    assert res.status_code == 200, res.text
    return res.json()


def _decisions(seed=3):
    """(seat, private view, action) of every Decision in one RuleAgent round."""
    position = generate_full_position_pool(seed=seed, n=1)[0]
    seen = []
    play_full_round([RuleAgent()] * 4, position.state, position.grand_prefixes,
                    state_observer=lambda seat, gs, action: seen.append(
                        (gs.private_view(seat), action)))
    return seen


def test_grandmaster_searches_play_decisions_and_reports_it(serve):
    app, client = serve()
    health = client.get("/health").json()
    assert "grandmaster" in health["agents"]
    assert health["agent_models"]["grandmaster"] == "m+search4"
    assert health["agent_models"]["master"] == "m"

    plays = [ps for ps, _a in _decisions() if is_searched(ps)][::6]
    assert len(plays) > 2
    for ps in plays:
        body = _act(client, ps)
        assert body["search"] in ("kept", "changed")
        assert body["model_id"] == "m+search4" and body["fallback_used"] is False
        legal = [action_to_json(a) for a in legal_actions_for(ps)]
        assert body["action"] in legal
        if body["search"] == "kept":
            assert body["action"] == _act(client, ps, "master")["action"]
        assert _act(client, ps)["action"] == body["action"]  # same Decision, same answer
    text = client.get("/metrics").text
    assert 'tichu_search_total{outcome="kept"}' in text
    assert "tichu_search_latency_p95_ms" in text


def test_everything_else_is_the_policys_answer(serve):
    _app, client = serve()
    states = [ps for ps, _a in _decisions()]
    others = [ps for ps in states if not is_searched(ps)][:8]
    ps = next(ps for ps in states if is_searched(ps))
    for pending in (MahjongWishPending(player=ps.player), DragonGivePending(winner=ps.player, points=25)):
        others.append(dataclasses.replace(
            ps, public=dataclasses.replace(ps.public, pending_decision=pending)))
    for ps in others:
        body = _act(client, ps)
        assert body["search"] is None
        assert body["action"] == _act(client, ps, "master")["action"]
    ps = deal_initial_state(seed=0).private_view(0)
    call = client.post("/call", json={
        "difficulty": "grandmaster", "kind": "tichu",
        "private_state": private_state_to_json(ps)})
    assert call.status_code == 200 and call.json()["model_id"] == "m+search4"


def test_out_of_time_serves_the_policys_move(serve):
    _app, client = serve(time_limit_s=0.0)
    ps = next(ps for ps, _a in _decisions() if is_searched(ps))
    body = _act(client, ps)
    assert body["search"] == "timeout" and body["fallback_used"] is False
    assert body["action"] == _act(client, ps, "master")["action"]


def test_a_dead_worker_is_replaced(serve):
    app, client = serve()
    ps = next(ps for ps, _a in _decisions() if is_searched(ps))
    agent = app.state.agent_registry["grandmaster"]
    for process in list(agent._pool._processes.values()):
        process.kill()
        process.join()
    body = _act(client, ps)
    assert body["search"] == "error"
    assert body["action"] == _act(client, ps, "master")["action"]
    assert _act(client, ps)["search"] in ("kept", "changed")


def test_a_worker_that_cannot_load_stops_the_service(tmp_path):
    with pytest.raises(concurrent.futures.process.BrokenProcessPool):
        create_app(_config(tmp_path, stages=[2, 3]))  # must end at worlds=4


def test_grandmaster_is_optional(tmp_path):
    config = _config(tmp_path)
    del config["agents"]["grandmaster"]
    client = TestClient(create_app(config))
    assert "grandmaster" not in client.get("/health").json()["agents"]
    ps = deal_initial_state(seed=0).private_view(0)
    res = client.post("/act", json={
        "difficulty": "grandmaster", "private_state": private_state_to_json(ps)})
    assert res.status_code == 400
    assert "search" not in client.get("/metrics").text


def test_wire_states_can_be_searched():
    """Search deals the unseen cards, so a decoded state must know what was played."""
    for ps, _a in _decisions(seed=5):
        wire = private_state_from_json(private_state_to_json(ps))
        assert wire.public.played_cards_this_round == ps.public.played_cards_this_round
        assert sample_uniform_world(wire, random.Random(1)).hands == \
            sample_uniform_world(ps, random.Random(1)).hands

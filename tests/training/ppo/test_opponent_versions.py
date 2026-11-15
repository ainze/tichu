"""Opponent weight files carry a featurizer version (ADR-0046 point 9).

v8 is non-additive: a v7 net cannot read v8 vectors and no widening bridges the
two. So a rollout-weights `.pt` (`{"models": {net: state_dict}}`) must say which
featurizer it was trained on, and a run must refuse a file from another
generation unless the config declares it as a pre-v8 gate opponent. An unstamped
file predates the stamp and is therefore pre-v8 — never silently "current".
"""

import pytest
import torch

from tichu_training.awr.value_baseline import ValueBaseline
from tichu_training.cli.train_cotrain import _build_models
from tichu_training.featurizer import FEATURIZER_VERSION
from tichu_training.perfect_info import PERFECT_INFO_DIM
from tichu_training.ppo.opponent_files import (
    OpponentVersionError,
    load_opponent_weights,
)
from tichu_training.ppo.rollout_parallel import save_rollout_weights

_ARCH = {
    "model": dict(skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16, head_hidden=16),
    "schupfen_model": {"skill_dim": 8, "hidden": 16},
    "call_model": {"skill_dim": 8, "hidden": 16},
}


def _write_current(path):
    critic = ValueBaseline(PERFECT_INFO_DIM, hidden=16, depth=1)
    save_rollout_weights(str(path), _build_models(_ARCH), critic)


def _write_unstamped(path):
    models = _build_models(_ARCH)
    torch.save({"models": {k: m.state_dict() for k, m in models.items()}}, str(path))


def test_written_opponent_files_are_stamped_and_load_as_current(tmp_path):
    path = tmp_path / "champ.pt"
    _write_current(path)

    state = load_opponent_weights(str(path))

    assert state["featurizer_version"] == FEATURIZER_VERSION
    assert set(state["models"]) == {"play", "schupfen", "tichu", "grand"}


def test_an_unstamped_legacy_file_is_never_loaded_as_current(tmp_path):
    path = tmp_path / "cpfix.pt"
    _write_unstamped(path)

    with pytest.raises(OpponentVersionError) as err:
        load_opponent_weights(str(path), name="cpfix")

    msg = str(err.value)
    assert FEATURIZER_VERSION in msg and "pre-v8" in msg and "cpfix" in msg


def test_a_file_stamped_with_another_version_names_both_versions(tmp_path):
    path = tmp_path / "old.pt"
    _write_current(path)
    state = torch.load(str(path), weights_only=False)
    state["featurizer_version"] = "v7"
    torch.save(state, str(path))

    with pytest.raises(OpponentVersionError) as err:
        load_opponent_weights(str(path), name="old")

    msg = str(err.value)
    assert "v7" in msg and FEATURIZER_VERSION in msg


def test_a_declared_v7_opponent_accepts_unstamped_and_v7_stamped_files(tmp_path):
    legacy = tmp_path / "legacy.pt"
    _write_unstamped(legacy)
    load_opponent_weights(str(legacy), declared="v7")

    stamped = tmp_path / "v7.pt"
    _write_current(stamped)
    state = torch.load(str(stamped), weights_only=False)
    state["featurizer_version"] = "v7"
    torch.save(state, str(stamped))
    load_opponent_weights(str(stamped), declared="v7")


def test_a_declared_v7_opponent_rejects_a_current_file(tmp_path):
    path = tmp_path / "champ.pt"
    _write_current(path)

    with pytest.raises(OpponentVersionError) as err:
        load_opponent_weights(str(path), declared="v7", name="champ")

    assert "v7" in str(err.value) and FEATURIZER_VERSION in str(err.value)


# --- config surface: `featurizer: v7` on an extra_opponents entry ---------------------

from tichu_training.cli.train_cotrain import resolve_gate_opponents  # noqa: E402

_BASE = [("champion", "champ.pt")]


def test_a_declared_v7_gate_opponent_is_scored_but_kept_out_of_the_rollout():
    r = resolve_gate_opponents(
        [{"name": "served", "path": "s.pt", "featurizer": "v7", "rollout": False}],
        base_cycle=list(_BASE), greedy=True)

    assert ("served", "s.pt") in r.eval_cycle
    assert ("served", "s.pt") not in r.opp_cycle
    assert r.featurizer_versions == {"champion": FEATURIZER_VERSION, "served": "v7"}


def test_a_v7_opponent_in_the_rollout_league_fails_fast():
    # rollout defaults to require (true), so a bare v7 entry would be rolled out.
    with pytest.raises(ValueError, match="rollout"):
        resolve_gate_opponents(
            [{"name": "served", "path": "s.pt", "featurizer": "v7"}],
            base_cycle=list(_BASE), greedy=True)


def test_the_rollout_league_refuses_a_pre_v8_opponent_file(tmp_path):
    # Defence behind the config check: the rollout worker's league opponent loads
    # through the version check, so an unstamped (pre-v8) file cannot slip in.
    from tichu_training.ppo.rollout_parallel import _init_worker, _league_opponent

    path = tmp_path / "legacy.pt"
    _write_unstamped(path)
    _init_worker(_ARCH, 16, 1, True)

    with pytest.raises(OpponentVersionError, match="pre-v8"):
        _league_opponent(str(path), skill_decile=9, seed=0, train_wish=False)


def test_a_v7_gate_opponent_and_a_v8_learner_play_a_paired_match(tmp_path, monkeypatch, caplog):
    # The greedy gate rebuilds a declared-v7 opponent at the v7 width and plays it
    # through the frozen v7 featurizer, in the same process as the v8 learner. A
    # shape error would not crash — MLAgent falls back to a random legal action —
    # so the test watches the vectors each featurizer hands out and the fallback log.
    import logging

    from tichu_eval.full_position_pool import generate_full_position_pool
    from tichu_training import featurizer as fz_v8
    from tichu_training import featurizer_v7_frozen as fz_v7
    from tichu_training.ppo.greedy_gate import record_greedy_window
    from tichu_training.ppo.promotion_gate import PromotionGate

    assert (fz_v7.FEATURIZER_OUTPUT_DIM, fz_v8.FEATURIZER_OUTPUT_DIM) == (824, 797)
    seen = {"v7": set(), "v8": set()}

    def spy(module, tag):
        real = module.featurize

        def featurize(ps):
            out = real(ps)
            seen[tag].add(out.shape[0])
            return out
        monkeypatch.setattr(module, "featurize", featurize)

    spy(fz_v7, "v7")
    spy(fz_v8, "v8")

    v7_path = tmp_path / "served_v7.pt"
    torch.manual_seed(1)
    v7_models = _build_models(_ARCH, featurizer_version="v7")
    torch.save({"models": {k: m.state_dict() for k, m in v7_models.items()}}, str(v7_path))
    torch.manual_seed(2)
    learner = _build_models(_ARCH)

    n_deals = 2
    gate = PromotionGate(opponents=("served",), window_games=2 * n_deals, seed=0)
    caplog.set_level(logging.ERROR, logger="tichu_inference.ml_agent")
    record_greedy_window(
        gate, learner, [("served", str(v7_path))], arch_cfg=_ARCH,
        positions=generate_full_position_pool(seed=3, n=n_deals),
        skill_decile=9, workers=1, export_root=tmp_path / "_gate_export",
        featurizer_versions={"served": "v7"},
    )

    assert gate.n("served") == 2 * n_deals
    assert seen == {"v7": {824}, "v8": {797}}
    assert not [r for r in caplog.records if "fallback" in r.getMessage()]


def test_an_unknown_opponent_featurizer_is_rejected():
    with pytest.raises(ValueError, match="v6"):
        resolve_gate_opponents(
            [{"name": "x", "path": "x.pt", "featurizer": "v6", "rollout": False}],
            base_cycle=list(_BASE), greedy=True)

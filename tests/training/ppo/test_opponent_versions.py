"""Opponent weight files carry a featurizer version (ADR-0046 point 9).

v8 is non-additive: a v7 net cannot read v8 vectors and no widening bridges the
two. So a rollout-weights `.pt` (`{"models": {net: state_dict}}`) must say which
featurizer it was trained on, and a run must refuse a file from another
generation (the Rust engine plays the live featurizer only). An unstamped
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
from tichu_training.ppo.rust_rollout import save_rollout_weights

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


# --- config surface: `featurizer:` on an extra_opponents entry ------------------------

from tichu_training.cli.train_cotrain import resolve_gate_opponents  # noqa: E402

_BASE = [("champion", "champ.pt")]


def test_a_declared_v7_gate_opponent_is_refused():
    # The Rust engine computes the live featurizer only (ADR-0050 phase 6).
    with pytest.raises(ValueError, match="v7"):
        resolve_gate_opponents(
            [{"name": "served", "path": "s.pt", "featurizer": "v7", "rollout": False}],
            base_cycle=list(_BASE), greedy=True)


def test_an_unknown_opponent_featurizer_is_rejected():
    with pytest.raises(ValueError, match="v6"):
        resolve_gate_opponents(
            [{"name": "x", "path": "x.pt", "featurizer": "v6", "rollout": False}],
            base_cycle=list(_BASE), greedy=True)

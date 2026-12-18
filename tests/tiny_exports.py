"""Tiny random nets exported the way the gate exports them, for tests that play
Rounds on the Rust engine (the drift benchmark, matches)."""
from pathlib import Path

import torch

TINY_ARCH = {
    "model": {"skill_dim": 4, "trunk_hidden": 16, "trunk_depth": 1, "trunk_out_dim": 16,
              "head_hidden": 16, "use_legal_mask": True},
    "schupfen_model": {"skill_dim": 4, "hidden": 16, "depth": 1},
    "call_model": {"skill_dim": 4, "hidden": 16},
}


def tiny_export(out_dir, seed: int) -> dict:
    """Export tiny random play/schupfen/tichu/grand nets to `out_dir`; returns the
    agent kwargs (checkpoint_path, schupfen_path, tichu_call_path, grand_call_path)."""
    from tichu_training.cli.train_cotrain import _build_models
    from tichu_training.ppo.greedy_gate import export_live_models

    torch.manual_seed(seed)
    models = _build_models(TINY_ARCH)
    return export_live_models(models, Path(out_dir))

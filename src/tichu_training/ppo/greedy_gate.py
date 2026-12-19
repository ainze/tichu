"""Greedy-margin source for the champion promotion gate (option A, ADR-0034 follow-up).

The gate's original margin was the SAMPLED PPO rollout reward. That signal inflates
as the policy sharpens — a low-entropy learner is barely hurt by sampling while the
higher-entropy BC opponent is, so the *sampled* margin grows even as DEPLOYED (greedy)
strength falls (the 2026-06-18 close: rollout +22->+62 while the tournament fell
+3.29->+1.96; 201 phantom promotions). This module replaces that source with a GREEDY
mini-tournament: it exports the live learner nets and each pool opponent to TorchScript
and runs the deployed `MLAgent` (rank-by-logit play + threshold calls + partner-trick
guard + the learned dragon head) seat-swapped via `collect_pair_deltas` — i.e. exactly
what `check_cotrain` measures. The per-deal margins feed the unchanged `PromotionGate`
(it bootstraps its own CI), so the verdict / promote / reanchor logic is untouched; only
the SOURCE of the margins changes.

Faithful by construction: it reuses the deployed greedy path, so there is no
greedy-rollout-vs-MLAgent gap (the reason option (B) — a greedy mode bolted onto
`BatchedCoTrainPolicy` — was rejected: it would have to re-derive MLAgent semantics
and reconcile the train/eval dragon-give mismatch, reintroducing the very gap this fix
removes).

Cost: an export + two greedy tournaments per gate window (CPU). Run at LOW cadence with
a modest worker count; the persistent rollout pool stays alive during the eval, so peak
memory is rollout_workers + greedy_workers processes (OOM risk, ADR-0034) — keep
`greedy_n_deals` / `greedy_workers` small.
"""

from functools import partial
from pathlib import Path

import numpy as np
import torch

from tichu_eval.tournament import collect_pair_deltas
from tichu_export.torchscript import export_torchscript
from tichu_training.action_space import ACTION_SPACE_VERSION
from tichu_training.featurizer import FEATURIZER_VERSION

# Side-effect import: registers the "ml" agent factory so the spawned tournament
# workers can rebuild MLAgents from the builder partials (mirrors check_cotrain).
import tichu_inference.ml_agent  # noqa: F401
from tichu_training.cli.check_cotrain import _EXPORT_NAMES, _build_agent

_NET_TYPES = ("play", "schupfen", "tichu", "grand")


def _agent_kwargs(paths: dict) -> dict:
    """The four TorchScript paths as MLAgent constructor kwargs."""
    return {
        "checkpoint_path": paths["play"],
        "schupfen_path": paths["schupfen"],
        "tichu_call_path": paths["tichu"],
        "grand_call_path": paths["grand"],
    }


def export_live_models(models: dict, out_dir, *,
                       featurizer_version: str = FEATURIZER_VERSION) -> dict:
    """Export the LIVE learner nn.Modules (play/schupfen/tichu/grand) to TorchScript
    under `out_dir`, returning the MLAgent kwargs. Mirrors `check_cotrain.export_nets`
    but skips the `.bin` round-trip — the gate has the modules in memory. Only the play
    policy carries the play Action-Space stamp; the standalone nets carry an empty one
    (matches `export_nets` / `export_model`).

    `featurizer_version` is the generation the nets were built for (default: this
    run's); an older gate opponent is traced at its own width and stamped with its
    own version, so `MLAgent` loads it only with the matching frozen featurizer."""
    from tichu_training.featurizer_versions import output_dim

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    width = output_dim(featurizer_version)
    example = (torch.randn(1, width), torch.tensor([0], dtype=torch.long))
    paths: dict[str, str] = {}
    for net_key in _NET_TYPES:
        dest = out / _EXPORT_NAMES[net_key]
        if net_key == "play":
            # v7 (ADR-0044): the policy may take the legal mask as a third
            # forward argument. `export_policy_module` picks the trace arity and
            # writes the stamp MLAgent reads — sharing it with the CLI export is
            # what stops the gate and the shipped bundle disagreeing about the
            # contract.
            from tichu_training.cli.export_model import export_policy_module

            export_policy_module(models[net_key], dest,
                                 featurizer_version=featurizer_version)
        else:
            export_torchscript(
                models[net_key], example_inputs=example,
                featurizer_version=featurizer_version,
                action_space_version="",
                output_path=dest,
            )
        paths[net_key] = str(dest)
    return _agent_kwargs(paths)


def export_opponent(weights_path: str, arch_cfg: dict, out_dir, *,
                    featurizer_version: str = FEATURIZER_VERSION) -> dict:
    """Rebuild a pool opponent from its rollout-weights `.pt`
    ({"models": {net: state_dict}, "critic": ...}) and export it to TorchScript.
    `arch_cfg` carries the model/schupfen_model/call_model arch so `_build_models`
    reconstructs the exact net shapes.

    The file's featurizer stamp is checked against `featurizer_version` (ADR-0046
    point 9). An older opponent (`"v7"`) is rebuilt at that generation's input
    width; the hidden arch is still `arch_cfg`'s."""
    from tichu_training.cli.train_cotrain import _build_models
    from tichu_training.ppo.opponent_files import featurizer_module, load_opponent_weights

    featurizer_module(featurizer_version)  # a declarable opponent version
    models = _build_models(arch_cfg, featurizer_version=featurizer_version)
    state = load_opponent_weights(weights_path, declared=featurizer_version)
    for net_key in _NET_TYPES:
        models[net_key].load_state_dict(state["models"][net_key])
    return export_live_models(models, out_dir, featurizer_version=featurizer_version)


def greedy_pair_margins(
    learner_kwargs: dict, opp_kwargs: dict, positions, *,
    skill_decile: int, workers: int = 1,
    opp_featurizer_version: str = FEATURIZER_VERSION, lockstep: bool = False,
    device: str = "cpu", pool=None, engine: str = "python",
) -> tuple[np.ndarray, np.ndarray]:
    """Seat-swapped greedy learner-minus-opponent margins over `positions` as
    `(totals, call_bonuses)` — 2*len(positions) values each, one per paired
    observation, index-aligned. Builds two deployed greedy `MLAgent`s from the
    exported TorchScript and reuses the tournament's `collect_pair_deltas` — the same
    per-Position observations `check_cotrain`'s bootstrap draws from. Builders are
    module-level `partial`s (spawn-safe) so a `workers>1` tournament can rebuild its
    agents per worker.

    The call-bonus stream used to be discarded here. It is the half that made the
    iter27008 champion read as +0.14 overall while being +5.5 on card play and -5.4
    on calls — a trade invisible to a total-only gate for 27k iterations.

    `opp_featurizer_version` is the generation the opponent's export was built for;
    an older opponent's agent is built with its frozen featurizer injected (ADR-0046 point 9).

    `device` != "cpu" (greedy_device) puts each worker's agent nets on that GPU via
    `OnDevice`; the agents' decisions are unchanged (same greedy argmax)."""
    if engine == "rust" and opp_featurizer_version == FEATURIZER_VERSION:
        # ADR-0050 phase 3: Rust plays every Round in one process, the nets run in
        # batches on `device`. Same greedy decisions as MLAgent except ties between
        # equal realisations of one Intent; an older-generation opponent stays on
        # the Python path below.
        from tichu_eval.rust_match import load_match_nets, play_positions_rust
        return play_positions_rust(
            load_match_nets(**learner_kwargs, device=device),
            load_match_nets(**opp_kwargs, device=device),
            positions, skill_decile=skill_decile)

    from tichu_training.ppo.on_device import agent_on_device
    from tichu_training.ppo.opponent_files import build_ml_agent_for

    builder_learner = partial(_build_agent, "ml", skill_decile=skill_decile, **learner_kwargs)
    builder_opp = partial(build_ml_agent_for, opp_featurizer_version,
                          skill_decile=skill_decile, **opp_kwargs)
    if device != "cpu":
        builder_learner = partial(agent_on_device, device, builder_learner)
        builder_opp = partial(agent_on_device, device, builder_opp)
    totals, call_bonus = collect_pair_deltas(
        builder_learner, builder_opp, positions, workers=workers, lockstep=lockstep,
        pool=pool,
    )
    return totals, call_bonus


def record_greedy_window(
    gate, learner_models: dict, opp_cycle, *,
    arch_cfg: dict, positions, skill_decile: int, workers: int, export_root,
    featurizer_versions: dict[str, str] | None = None, lockstep: bool = False,
    device: str = "cpu", pool=None, engine: str = "python", rust_device: str = "cpu",
) -> None:
    """Run ONE greedy mini-tournament of the live learner vs EACH pool opponent in
    `opp_cycle` (`[(name, weights_path), ...]`) and record the per-deal margins into
    `gate`. A single call fills every opponent's window (2*len(positions) obs each), so
    — unlike the sampled gate's per-iteration accumulation — the verdict can be drawn
    immediately after. The learner is exported once and reused across opponents.

    `featurizer_versions` maps an opponent name to the featurizer version it plays
    through (`GateOpponents.featurizer_versions`); a name absent from it is this
    run's version."""
    root = Path(export_root)
    learner_kwargs = export_live_models(learner_models, root / "learner")
    for name, weights_path in opp_cycle:
        version = (featurizer_versions or {}).get(name, FEATURIZER_VERSION)
        opp_kwargs = export_opponent(weights_path, arch_cfg, root / f"opp_{name}",
                                     featurizer_version=version)
        totals, call_bonus = greedy_pair_margins(
            learner_kwargs, opp_kwargs, positions,
            skill_decile=skill_decile, workers=workers, opp_featurizer_version=version,
            device=rust_device if engine == "rust" else device, pool=pool,
            lockstep=lockstep, engine=engine,
        )
        # The promote decision stays on `totals`; the split rides along as diagnostics
        # so a card-play-for-call-bonus trade is visible per window instead of only at
        # ship time. card_play is the residual, so the two always sum to the total.
        gate.record(name, totals, components={
            "card_play": totals - call_bonus,
            "call_bonus": call_bonus,
        })


def window_cycle(cycle, observe_only, eval_idx: int, observe_every: int = 1) -> list:
    """The opponents one greedy window plays: every required opponent always, the
    observe-only ones only on every `observe_every`-th window (`eval_idx` = boundary //
    greedy_every). Observe-only streams never gate a promotion (`PromotionGate.ready`
    / `verdict` skip them), so thinning them leaves the ratchet untouched; they only
    resolve more slowly. `observe_every <= 1` plays everyone every window."""
    every = max(1, int(observe_every))
    skip = set(observe_only) if eval_idx % every else set()
    return [(name, path) for name, path in cycle if name not in skip]

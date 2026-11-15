"""Opponent weight files and the featurizer generation they belong to (ADR-0046 point 9).

A rollout-weights `.pt` (`{"models": {net: state_dict}, ...}`) is what the rollout
league and the greedy promotion gate rebuild an opponent from. v8 is non-additive,
so a net from an older featurizer generation cannot read this run's vectors and no
widening bridges the gap. Every such file is therefore stamped with the featurizer
version it was trained on (`save_rollout_weights` writes the stamp) and checked when
it is loaded:

  * declared as this run's version (the default): the stamp must equal
    `FEATURIZER_VERSION`. An UNSTAMPED file predates the stamp and is pre-v8 —
    it is never silently treated as current.
  * declared as a pre-v8 gate opponent (`featurizer: v7` on an `extra_opponents`
    entry): the stamp must be that version, or absent (a legacy file).

Pre-v8 opponents are gate/eval only. They play through their frozen featurizer
(`featurizer_v7_frozen`) in `MLAgent`; the batched rollout policies call the live
featurizer, so a pre-v8 opponent can never enter the rollout league.
"""

import importlib

import torch

from tichu_training.featurizer import FEATURIZER_VERSION

STAMP_KEY = "featurizer_version"

# Pre-v8 generations a gate opponent may be declared as, and the frozen featurizer
# module each plays through.
_FROZEN_FEATURIZERS = {
    "v7": "tichu_training.featurizer_v7_frozen",
}
_LIVE_FEATURIZER = "tichu_training.featurizer"


class OpponentVersionError(ValueError):
    """An opponent file's featurizer generation does not match how it is used."""


def featurizer_module(version: str):
    """The featurizer module an opponent of `version` plays through."""
    if version == FEATURIZER_VERSION:
        return importlib.import_module(_LIVE_FEATURIZER)
    if version in _FROZEN_FEATURIZERS:
        return importlib.import_module(_FROZEN_FEATURIZERS[version])
    raise OpponentVersionError(
        f"unknown opponent featurizer {version!r}: this run is {FEATURIZER_VERSION}; "
        f"declarable pre-v8 gate featurizers: {sorted(_FROZEN_FEATURIZERS)}")


def declared_featurizer(spec: dict) -> str:
    """The featurizer an `extra_opponents` entry is declared as (default: this run's)."""
    version = str(spec.get("featurizer", FEATURIZER_VERSION))
    featurizer_module(version)  # validates the name
    return version


def is_pre_v8(version: str) -> bool:
    return version != FEATURIZER_VERSION


def check_opponent_version(state: dict, *, declared: str = FEATURIZER_VERSION,
                           name: str | None = None, path=None) -> None:
    """Raise `OpponentVersionError` unless `state`'s stamp fits `declared`."""
    found = state.get(STAMP_KEY)
    who = f"opponent {name!r}" if name else "opponent"
    where = f" ({path})" if path else ""
    shown = found if found else "unstamped (pre-v8 legacy)"
    if declared == FEATURIZER_VERSION:
        if found != FEATURIZER_VERSION:
            raise OpponentVersionError(
                f"{who}{where} is featurizer {shown}, but this run is "
                f"{FEATURIZER_VERSION}. A pre-v8 file can only be a gate opponent: "
                f"declare it with `featurizer: v7` (and `rollout: false`).")
    elif found not in (None, declared):
        raise OpponentVersionError(
            f"{who}{where} is declared featurizer {declared}, but the file is "
            f"stamped {found} (this run is {FEATURIZER_VERSION}).")


def load_opponent_weights(path, *, declared: str = FEATURIZER_VERSION,
                          name: str | None = None) -> dict:
    """`torch.load` an opponent file and check its featurizer stamp against `declared`."""
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    check_opponent_version(state, declared=declared, name=name, path=path)
    return state


def build_ml_agent_for(featurizer_version: str, **kwargs):
    """Spawn-safe `ml`-agent builder that injects the featurizer for
    `featurizer_version` (a module object does not pickle; its version string does)."""
    from tichu_ml.registry import build_agent

    import tichu_inference.ml_agent  # noqa: F401 — registers the "ml" factory

    return build_agent("ml", featurizer=featurizer_module(featurizer_version), **kwargs)

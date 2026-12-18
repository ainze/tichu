"""Opponent weight files and the featurizer generation they belong to (ADR-0046 point 9).

A rollout-weights `.pt` (`{"models": {net: state_dict}, ...}`) is what the rollout
league and the greedy promotion gate rebuild an opponent from. v8 is non-additive,
so a net from an older featurizer generation cannot read this run's vectors and no
widening bridges the gap. Every such file is therefore stamped with the featurizer
version it was trained on (`save_rollout_weights` writes the stamp) and checked when
it is loaded:

the stamp must equal `FEATURIZER_VERSION`. An UNSTAMPED file predates the stamp
and is pre-v8 — it is never silently treated as current.

Pre-v8 opponents could once play the gate through a frozen featurizer; the Rust
engine computes the live featurizer only (ADR-0050 phase 6), so they are refused.
"""

import torch

from tichu_training import featurizer_versions
from tichu_training.featurizer import FEATURIZER_VERSION

STAMP_KEY = "featurizer_version"

# Older generations an `extra_opponents` entry may be declared as: none since the
# frozen featurizers went with the Python engine (ADR-0050 phase 6).
_GATE_ONLY_VERSIONS: tuple[str, ...] = ()


class OpponentVersionError(ValueError):
    """An opponent file's featurizer generation does not match how it is used."""


def featurizer_module(version: str):
    """The featurizer module an opponent of `version` plays through."""
    if not (featurizer_versions.is_live(version) or version in _GATE_ONLY_VERSIONS):
        raise OpponentVersionError(
            f"unknown opponent featurizer {version!r}: this run is {FEATURIZER_VERSION}; "
            f"declarable gate-only featurizers: {sorted(_GATE_ONLY_VERSIONS)}")
    return featurizer_versions.featurizer_module(version)


def declared_featurizer(spec: dict) -> str:
    """The featurizer an `extra_opponents` entry is declared as (default: this run's)."""
    version = str(spec.get("featurizer", FEATURIZER_VERSION))
    featurizer_module(version)  # validates the name
    return version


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
                f"{FEATURIZER_VERSION}; only {FEATURIZER_VERSION} opponents can play.")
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

"""Featurizer generations: the one owner of "which featurizer is this".

A process runs one LIVE featurizer (`tichu_training.featurizer`) and can play older
Checkpoints through frozen copies of the featurizer they were trained on
(`featurizer_v5_frozen`, `featurizer_v7_frozen`). Everything that asks "which module
does version X play through", "how wide is a version-X vector" or "does a version-X
net expect this input convention" asks here, so a future bump changes one file.

Properties of a generation are named for what they mean, not for "older than the
live one": `trained_on_round_local_scores` and `pins_grand_seat_to_act` describe
the pre-v8 training regime and stay true of v5/v7 (and false of v8) after a v9.

There is no v6 module: the v6 featurizer became v7 additively (ADR-0044) and was
never frozen, so a `"v6"` request fails here instead of silently playing v8.
"""

from __future__ import annotations

import importlib
from types import ModuleType

from tichu_training.featurizer import FEATURIZER_VERSION as LIVE_VERSION

# version -> the module a net of that generation featurizes through.
_MODULES: dict[str, str] = {
    "v5": "tichu_training.featurizer_v5_frozen",
    "v7": "tichu_training.featurizer_v7_frozen",
    LIVE_VERSION: "tichu_training.featurizer",
}

# Generations trained before v8 (ADR-0046, #104): every training round started at
# 0-0 (so `team_scores` was round-local) and the Grand Tichu decision was
# featurized with `current_player` pinned to seat 0. Fixed history, not "< live".
_PRE_V8: frozenset[str] = frozenset({"v5", "v6", "v7"})

# Generations whose layout is an APPEND to the previous one, so a net of the
# previous generation widens into them exactly (Net Widening, ADR-0044). v8
# re-indexes every per-seat section relative to the acting seat (ADR-0046) and is
# not one; Net Widening ends at v7.
_ADDITIVE: frozenset[str] = frozenset({"v7"})


class UnknownFeaturizerVersion(ValueError):
    """No featurizer module for this version exists in this process."""


def known_versions() -> list[str]:
    return sorted(_MODULES)


def featurizer_module(version: str) -> ModuleType:
    """The featurizer module a net of `version` plays through."""
    try:
        name = _MODULES[version]
    except KeyError:
        raise UnknownFeaturizerVersion(
            f"no featurizer module for {version!r} in this process (live is "
            f"{LIVE_VERSION}; available: {known_versions()})") from None
    return importlib.import_module(name)


def output_dim(version: str) -> int:
    """Width of a version-`version` Feature Vector, read from its module."""
    return int(featurizer_module(version).FEATURIZER_OUTPUT_DIM)


def is_live(version: str) -> bool:
    """True iff `version` is this process's live featurizer."""
    return version == LIVE_VERSION


def trained_on_round_local_scores(version: str) -> bool:
    """A pre-v8 net: trained on within-round `team_scores` (every round from 0-0),
    so serving must feed it round-local scores, not the game score."""
    return version in _PRE_V8


def pins_grand_seat_to_act(version: str) -> bool:
    """A pre-v8 net: its Grand Tichu decision was featurized with
    `current_player` pinned to 0, so serving must reproduce that pin."""
    return version in _PRE_V8


def is_additive(version: str) -> bool:
    """`version`'s layout appends to its predecessor's (a Net Widening target)."""
    return version in _ADDITIVE

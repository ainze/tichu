"""Featurizer generations: the one owner of "which featurizer is this".

A process runs one LIVE featurizer (`tichu_training.featurizer`, computed in Rust).
The frozen copies older Checkpoints played through (v5, v7) went with the Python
engine in phase 6 of ADR-0050, so a net of another generation cannot play here.
Everything that asks "which module does version X play through" or "how wide is a
version-X vector" asks here, so a future bump changes one file.
"""

from __future__ import annotations

import importlib
from types import ModuleType

from tichu_training.featurizer import FEATURIZER_VERSION as LIVE_VERSION

# version -> the module a net of that generation featurizes through.
_MODULES: dict[str, str] = {
    LIVE_VERSION: "tichu_training.featurizer",
}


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

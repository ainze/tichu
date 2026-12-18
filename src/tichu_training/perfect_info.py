"""Perfect-Info critic input size (ADR-0033).

The **Perfect-Info Critic** (PTIE) sees all four hands at *training time*; the
**Policy Network** sees only the info-set and is the only thing at inference.
Its train-time input is the observable Feature Vector (`FEATURIZER_OUTPUT_DIM`,
965 at v8) followed by the three opponents' *true* hands on a `(3 × 56)`
relative-seat grid (next / partner / previous).

The Rust rollout builds the input (`rust_rollout._critic_input`); this module
keeps its size.
"""

from __future__ import annotations

from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM

_NUM_OPPONENTS = 3
_NUM_CARDS = 56

PERFECT_INFO_DIM: int = FEATURIZER_OUTPUT_DIM + _NUM_OPPONENTS * _NUM_CARDS

"""A co-training rollout's record: one `Trajectory` per learner-team seat and Round,
its `TrajectoryStep`s in time order (grand -> schupfen -> tichu -> plays). Written
by `rust_rollout.collect_rollout_rust`, read by `cotrain.build_cotrain_batch`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


class TrajectoryStep(NamedTuple):
    # `intent_index` is an int for Play / Call decisions, or the
    # `(to_next, to_partner, to_previous)` card-slot triple for Schupfen.
    # `decision_type` routes the step to its net + frozen-BC anchor in the update
    # (ADR-0034); it defaults to "play" so existing play records are unchanged.
    intent_index: object | None
    logprob: float | None
    value: float | None
    features: object | None = None
    legal_mask: object | None = None
    critic_features: object | None = None
    decision_type: str = "play"
    # True for a Bomb Window decision (ADR-0045). The update uses it to give the
    # play trunk the bombs-only (served) mask (`policy.trunk_play_masks`).
    bomb_window: bool = False


@dataclass
class Trajectory:
    """One learner-team seat's recorded experience for a single Round."""

    seat: int
    team: int
    reward: float = 0.0
    steps: list[TrajectoryStep] = field(default_factory=list)

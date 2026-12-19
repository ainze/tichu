"""Paired statistics for seat-swapped matches: one observation per deal.

`rust_match.play_positions_rust` returns two margins per Position, the two Seat-Swap
arrangements side by side. `pair_cluster` folds them into one per deal, and
`bootstrap_ci` draws its interval from those (`paired=True`), which the promotion
gate and every A/B use.
"""
from __future__ import annotations

import numpy as np


def pair_cluster(deltas: np.ndarray) -> np.ndarray:
    """Collapse seat-swap deltas into one observation per Position.

    A seat-swapped match emits the two arrangements of a single deal ADJACENTLY,
    and they are not independent: the deal's card luck
    enters them with opposite sign, so it cancels within the pair. Averaging the pair
    is the per-deal observation the experiment actually produces.

    Measured on the 40k wishfix-vs-cpfix3328 ship check: rho(t0, t1) = -0.42, and
    10.8% of deals cancel EXACTLY (both agents played the deal identically, so it
    carries zero information about which is better).
    """
    arr = np.asarray(deltas, dtype=float)
    if arr.size % 2:
        raise ValueError(
            f"paired CI needs an even number of seat-swap deltas, got {arr.size} — "
            "the two arrangements of a Position must both be present, adjacent")
    return arr.reshape(-1, 2).mean(axis=1)


def bootstrap_ci(
    deltas: np.ndarray, iters: int, rng: np.random.Generator, *, paired: bool = False,
) -> tuple[float, float, float]:
    """95% bootstrap CI for the mean delta.

    `paired=True` resamples per-DEAL pair means rather than the 2N individual
    arrangements — the correct cluster for a seat-swapped design. The point estimate
    is unchanged; only the interval narrows (the flat resample double-counts card
    luck that structurally cancels, so it reports uncertainty the design already
    removed). Opt-in, because not every caller's deltas are seat-swap pairs: the
    SAMPLED promotion-gate stream records one margin per game with no pairing.
    """
    if paired:
        deltas = pair_cluster(deltas)
    if len(deltas) == 0:
        return (0.0, 0.0, 0.0)
    mean = float(deltas.mean())
    if iters <= 0:
        return (mean, mean, mean)
    idx = rng.integers(0, len(deltas), size=(iters, len(deltas)))
    boot_means = deltas[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return (mean, lo, hi)

"""Snapshot retention for long co-train runs.

The serving snapshots in `run_dir/snapshots` (`iter_NNNNN_<net>.bin`, four nets per
iteration, ~0.7 GB together) are written every `snapshot_every` iterations and are
only read offline (`check_cotrain`, exports). Resume uses `train_state.bin` and the
gate uses `_champion.pt`, so nothing in training depends on them. Over a multi-day
run they grow by hundreds of GB a day.

Policy (`snapshot_retention`):
  - "since_promotion" (default): keep every promotion's snapshot (the champion
    history) and the snapshots after the latest promotion; delete the other
    (learner) snapshots older than it. Of the snapshots after the
    promotion, keep only the newest `snapshot_keep_last` (0 = no cap) so a long
    stretch without a promotion cannot fill the disk.
  - "all": keep everything (the old behaviour).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

_SNAP_RE = re.compile(r"^iter_(\d+)_[a-z_]+\.bin$")
MODES = ("since_promotion", "all")


def snapshot_iters(snapshots_dir: Path) -> dict[int, list[Path]]:
    """Snapshot files grouped by iteration."""
    out: dict[int, list[Path]] = {}
    for p in Path(snapshots_dir).iterdir():
        m = _SNAP_RE.match(p.name)
        if m and p.is_file():
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def promotions_from_log(gate_log_path: Path) -> set[int]:
    """Every promoted iteration in `promotion_gate.csv` (empty: no gate / none yet)."""
    path = Path(gate_log_path)
    if not path.exists():
        return set()
    with path.open(newline="") as fh:
        return {int(row["iter"]) for row in csv.DictReader(fh)
                if str(row.get("promoted", "")).strip() == "1"}


def last_promotion_from_log(gate_log_path: Path) -> int | None:
    """Latest promoted iteration in `promotion_gate.csv`, or None (no gate / none yet)."""
    return max(promotions_from_log(gate_log_path), default=None)


def iters_to_delete(iters: list[int], last_promotion: int | None, keep_last: int,
                    promotions: set[int] | frozenset[int] = frozenset()) -> list[int]:
    """Which snapshot iterations the since_promotion policy drops.

    Kept: every promotion iteration (the champion history; promotions are rare),
    plus the newest `keep_last` (0 = all) of the iterations after the latest
    promotion. Before any promotion, everything counts as "after"."""
    keep = set(promotions) | ({last_promotion} if last_promotion is not None else set())
    after = sorted(i for i in iters
                   if i not in keep and (last_promotion is None or i > last_promotion))
    drop = [i for i in iters
            if i not in keep and last_promotion is not None and i < last_promotion]
    if keep_last > 0 and len(after) > keep_last:
        drop += after[:-keep_last]
    return sorted(drop)


def prune_snapshots(snapshots_dir: Path, last_promotion: int | None, *,
                    mode: str = "since_promotion", keep_last: int = 0,
                    promotions: set[int] | frozenset[int] = frozenset()) -> list[int]:
    """Apply the retention policy; returns the iterations whose files were deleted.
    A file that cannot be deleted (e.g. open in another process on Windows) is
    left for the next call."""
    if mode not in MODES:
        raise ValueError(f"snapshot_retention must be one of {MODES}, got {mode!r}")
    if mode == "all":
        return []
    groups = snapshot_iters(snapshots_dir)
    deleted = []
    for it in iters_to_delete(list(groups), last_promotion, keep_last, promotions):
        ok = True
        for p in groups[it]:
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                ok = False
        if ok:
            deleted.append(it)
    return deleted

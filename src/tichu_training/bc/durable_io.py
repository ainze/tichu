"""Appends that survive a storage outage.

The materialised bundles are written over many hours, often to a network
share. A plain `open("ab")` turns a three-minute network drop into a lost
run (2026-11-17: 32 h in). `append_array` retries instead, and makes the
retry safe: it records the file size before the first attempt and truncates
back to it before every retry, so a half-written chunk can never be left in
the middle of a file.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_RETRY_WAIT_SECONDS: float = 15.0
_RETRY_BUDGET_SECONDS: float = 6 * 3600.0


def append_array(
    path: Path,
    arr: np.ndarray,
    *,
    wait_seconds: float = _RETRY_WAIT_SECONDS,
    budget_seconds: float = _RETRY_BUDGET_SECONDS,
    _sleep=time.sleep,
) -> None:
    """Append `arr`'s bytes to `path`, retrying on `OSError` until
    `budget_seconds` is spent. The file ends either exactly `arr.nbytes`
    longer than it started, or the last `OSError` is raised."""
    base: int | None = None
    waited = 0.0
    while True:
        try:
            if base is None:
                base = path.stat().st_size if path.exists() else 0
            with path.open("r+b" if path.exists() else "wb") as fh:
                fh.truncate(base)
                fh.seek(base)
                arr.tofile(fh)
            if path.stat().st_size != base + arr.nbytes:
                raise OSError(
                    f"short write to {path}: expected {base + arr.nbytes} bytes, "
                    f"found {path.stat().st_size}"
                )
            return
        except OSError as exc:
            if waited >= budget_seconds:
                # Giving up: put the file back to its last good size if the
                # storage lets us, so a later resume never starts on a torn tail.
                if base is not None:
                    try:
                        with path.open("r+b") as fh:
                            fh.truncate(base)
                    except OSError:
                        pass
                raise
            log.warning(
                "append to %s failed (%s); retrying in %.0fs (%.0fs of %.0fs used)",
                path, exc, wait_seconds, waited, budget_seconds,
            )
            _sleep(wait_seconds)
            waited += wait_seconds


def existing_rows(path: Path, row_bytes: int) -> int:
    """Row count of an existing bundle file; raises if it is not a whole
    number of rows (a torn file must never be resumed onto)."""
    size = path.stat().st_size
    if size % row_bytes:
        raise ValueError(
            f"{path} holds {size} bytes, not a multiple of the {row_bytes}-byte row"
        )
    return size // row_bytes

"""An interrupted materialise must be resumable, and a storage outage must not
kill it. Pins the two behaviours added after the 2026-11-17 crash (a 3-minute
network drop 32 h into the v8 corpus)."""

import json
from pathlib import Path

import numpy as np
import pytest

from tichu_training.bc.durable_io import append_array, existing_rows
from tichu_training.bc.materialised import BCBundleWriter
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.to_parquet import stream_to_parquet

_SAMPLES = Path(__file__).resolve().parents[3] / "sample"
_GAME_IDS = ["2417500", "2417501"]
_TASKS = ("bc", "calls", "schupfen")


def _games(ids):
    return [
        parse_tch((_SAMPLES / f"{gid}.tch").read_text(encoding="utf-8"), game_id=gid)
        for gid in ids
    ]


def _dirs(root: Path) -> dict[str, Path]:
    return {t: root / t for t in _TASKS}


class _FlakyArray:
    """Writes half its bytes then raises, `failures` times, then succeeds."""

    def __init__(self, arr: np.ndarray, failures: int) -> None:
        self._arr = arr
        self.nbytes = arr.nbytes
        self._failures = failures

    def tofile(self, fh) -> None:
        if self._failures > 0:
            self._failures -= 1
            fh.write(self._arr.tobytes()[: self.nbytes // 2])
            raise OSError("share went away")
        self._arr.tofile(fh)


def test_append_array_retries_and_leaves_no_torn_chunk(tmp_path):
    path = tmp_path / "x.dat"
    first = np.arange(10, dtype=np.uint32)
    append_array(path, first)
    second = np.arange(100, 120, dtype=np.uint32)
    slept: list[float] = []

    append_array(path, _FlakyArray(second, failures=2), wait_seconds=1.0, _sleep=slept.append)

    assert slept == [1.0, 1.0]
    assert np.array_equal(
        np.fromfile(path, dtype=np.uint32), np.concatenate([first, second]),
    )


def test_append_array_gives_up_after_the_budget(tmp_path):
    path = tmp_path / "x.dat"
    append_array(path, np.arange(4, dtype=np.uint32))
    with pytest.raises(OSError):
        append_array(
            path, _FlakyArray(np.arange(8, dtype=np.uint32), failures=99),
            wait_seconds=1.0, budget_seconds=3.0, _sleep=lambda _s: None,
        )
    # The failed chunk is not left half-written: giving up restores the last
    # good size, so the next append starts clean.
    append_array(path, np.arange(2, dtype=np.uint32))
    assert np.array_equal(
        np.fromfile(path, dtype=np.uint32),
        np.concatenate([np.arange(4), np.arange(2)]).astype(np.uint32),
    )


def test_existing_rows_rejects_a_torn_file(tmp_path):
    path = tmp_path / "x.dat"
    path.write_bytes(b"\0" * 10)
    with pytest.raises(ValueError):
        existing_rows(path, 4)


def test_resumed_bundles_equal_an_uninterrupted_run(tmp_path):
    """Game 1, then a resume with game 2, must give byte-identical bundles and
    manifests to one run over both games — for all three task bundles."""
    whole = tmp_path / "whole"
    stream_to_parquet(_games(_GAME_IDS), tmp_path / "p_whole", bundle_dirs=_dirs(whole))

    parts = tmp_path / "parts"
    stream_to_parquet(_games(_GAME_IDS[:1]), tmp_path / "p1", bundle_dirs=_dirs(parts))
    for task in _TASKS:  # an interrupted run leaves no manifest
        (parts / task / "manifest.json").unlink()
    stream_to_parquet(
        _games(_GAME_IDS[1:]), tmp_path / "p2",
        bundle_dirs=_dirs(parts), bundle_resume=True,
    )

    for task in _TASKS:
        names = sorted(p.name for p in (whole / task).iterdir())
        assert names == sorted(p.name for p in (parts / task).iterdir())
        for name in names:
            a, b = (whole / task / name), (parts / task / name)
            if name == "manifest.json":
                assert json.loads(a.read_text()) == json.loads(b.read_text())
            else:
                assert a.read_bytes() == b.read_bytes(), f"{task}/{name} differs"


def test_resume_refuses_files_that_disagree(tmp_path):
    out = tmp_path / "bc"
    stream_to_parquet(_games(_GAME_IDS[:1]), tmp_path / "p", bundle_dirs={"bc": out})
    meta = out / "play_meta.dat"
    meta.write_bytes(meta.read_bytes()[:-12])  # drop one meta row only
    with pytest.raises(ValueError, match="disagree"):
        BCBundleWriter(out, resume=True)


def test_a_fresh_writer_still_truncates(tmp_path):
    out = tmp_path / "bc"
    stream_to_parquet(_games(_GAME_IDS[:1]), tmp_path / "p", bundle_dirs={"bc": out})
    assert (out / "play_meta.dat").stat().st_size > 0
    BCBundleWriter(out)
    assert (out / "play_meta.dat").stat().st_size == 0

import pytest

from tichu_training.ppo.snapshot_retention import (
    iters_to_delete, last_promotion_from_log, prune_snapshots, snapshot_iters,
)

_NETS = ("play", "schupfen", "tichu", "grand")


def _make(d, iters):
    for it in iters:
        for n in _NETS:
            (d / f"iter_{it:05d}_{n}.bin").write_bytes(b"x")


def test_keeps_the_latest_promotion_and_everything_after_it(tmp_path):
    _make(tmp_path, [25, 50, 75, 100, 125])
    deleted = prune_snapshots(tmp_path, 75)
    assert deleted == [25, 50]
    assert sorted(snapshot_iters(tmp_path)) == [75, 100, 125]


def test_caps_the_snapshots_after_the_promotion_but_never_drops_the_promotion(tmp_path):
    _make(tmp_path, [75, 100, 125, 150, 175])
    prune_snapshots(tmp_path, 75, keep_last=2)
    assert sorted(snapshot_iters(tmp_path)) == [75, 150, 175]


def test_before_any_promotion_only_the_cap_applies(tmp_path):
    _make(tmp_path, [25, 50, 75])
    assert prune_snapshots(tmp_path, None) == []
    prune_snapshots(tmp_path, None, keep_last=1)
    assert sorted(snapshot_iters(tmp_path)) == [75]


def test_all_mode_keeps_everything_and_bad_mode_is_rejected(tmp_path):
    _make(tmp_path, [25, 50])
    assert prune_snapshots(tmp_path, 50, mode="all") == []
    assert sorted(snapshot_iters(tmp_path)) == [25, 50]
    with pytest.raises(ValueError):
        prune_snapshots(tmp_path, 50, mode="latest")


def test_other_files_in_the_folder_are_left_alone(tmp_path):
    _make(tmp_path, [25, 50])
    (tmp_path / "notes.txt").write_text("keep")
    (tmp_path / "iter_00025_export.pt").write_bytes(b"x")
    prune_snapshots(tmp_path, 50)
    assert (tmp_path / "notes.txt").exists() and (tmp_path / "iter_00025_export.pt").exists()


def test_last_promotion_is_read_from_the_gate_log(tmp_path):
    log = tmp_path / "promotion_gate.csv"
    assert last_promotion_from_log(log) is None
    log.write_text("iter,opponent,promoted\n128,champion,1\n256,champion,0\n384,bc,1\n512,bc,0\n")
    assert last_promotion_from_log(log) == 384


def test_iters_to_delete_is_pure():
    assert iters_to_delete([10, 20, 30, 40], 20, 0) == [10]
    assert iters_to_delete([10, 20, 30, 40], 20, 1) == [10, 30]


def test_every_promotion_snapshot_is_kept(tmp_path):
    _make(tmp_path, [25, 50, 75, 100, 125, 150])
    prune_snapshots(tmp_path, 100, promotions={50, 100}, keep_last=1)
    assert sorted(snapshot_iters(tmp_path)) == [50, 100, 150]


def test_promotions_are_read_from_the_gate_log(tmp_path):
    from tichu_training.ppo.snapshot_retention import promotions_from_log
    log = tmp_path / "promotion_gate.csv"
    log.write_text("iter,opponent,promoted\n128,champion,1\n128,bc,1\n256,bc,0\n384,bc,1\n")
    assert promotions_from_log(log) == {128, 384}

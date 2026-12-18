"""`parse_bsw --bundle-out-dir ROOT --bundle-tasks ...` materialises one
bundle per task in the same replay pass (one parse pass, many outputs —
ADR-0020). The bundles land in ROOT/<task>/ subdirectories."""

from pathlib import Path

from tichu_training.bc.call_materialised import MemmapCallDataset
from tichu_training.bc.materialised import MemmapBCDataset
from tichu_training.bc.schupfen_materialised import MemmapSchupfenDataset
from tichu_training.cli.parse_bsw import main


_SAMPLES = Path(__file__).resolve().parents[3] / "sample"


def test_bundle_out_dir_writes_all_task_bundles_in_one_pass(tmp_path):
    parquet_out = tmp_path / "parquet"
    bundle_root = tmp_path / "bundles"
    rc = main([
        "--input", str(_SAMPLES),
        "--output", str(parquet_out),
        "--bundle-out-dir", str(bundle_root),
        # default --bundle-tasks all => bc, calls, schupfen
    ])
    assert rc == 0

    # Parquet shards still land as before.
    assert {p.stem for p in parquet_out.glob("*.parquet")}, "no parquet shards written"

    # Each task bundle is readable from its ROOT/<task>/ subdir, with rows.
    bc = MemmapBCDataset(bundle_root / "bc")
    assert bc.total > 0

    schupfen = MemmapSchupfenDataset(bundle_root / "schupfen")
    assert len(schupfen) > 0

    tichu = MemmapCallDataset(bundle_root / "calls", call_type="call_tichu")
    grand = MemmapCallDataset(bundle_root / "calls", call_type="call_grand_tichu")
    assert len(grand) > 0  # one per seat per validated round, always present

    # Provenance is populated by the consolidated pass (0/"" only for synthetic).
    # Schupfen carries game_id as int; calls carry it as the string split key.
    sample_ids = {int(p.stem) for p in _SAMPLES.glob("*.tch")}
    any_example = next(iter(schupfen))
    assert any_example.game_id in sample_ids
    grand_example = next(iter(grand))
    assert int(grand_example.game_id) in sample_ids

    assert not (bundle_root / "belief").exists()


def test_belief_is_not_a_bundle_task(tmp_path):
    # The belief bundle went with the Python replay (ADR-0050 phase 6).
    assert main(["--input", str(_SAMPLES), "--output", str(tmp_path / "p"),
                 "--bundle-out-dir", str(tmp_path / "b"), "--bundle-tasks", "belief"]) == 2


def test_bundle_tasks_subset_writes_only_selected(tmp_path):
    parquet_out = tmp_path / "parquet"
    bundle_root = tmp_path / "bundles"
    rc = main([
        "--input", str(_SAMPLES),
        "--output", str(parquet_out),
        "--bundle-out-dir", str(bundle_root),
        "--bundle-tasks", "schupfen",
    ])
    assert rc == 0
    assert (bundle_root / "schupfen").is_dir()
    assert not (bundle_root / "bc").exists()
    assert not (bundle_root / "calls").exists()


def test_unknown_bundle_task_is_rejected(tmp_path):
    rc = main([
        "--input", str(_SAMPLES),
        "--output", str(tmp_path / "parquet"),
        "--bundle-out-dir", str(tmp_path / "bundles"),
        "--bundle-tasks", "bogus",
    ])
    assert rc == 2

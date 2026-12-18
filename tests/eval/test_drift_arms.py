"""Behavioral Drift Benchmark — Fixed-Opponent arms, played on the Rust engine.

Subject arm: the Subject team (both partner seats) vs a BC opponent team, each
Pool deal played twice with Seat-Swap. BC arm: BC+BC vs BC+BC — greedy, so both
Seat-Swap halves are the same game; it is played once and read from both teams.
See GLOSSARY.md §"Behavioral Drift Benchmark".
"""

import pandas as pd

from tichu_eval.drift_arms import load_drift_log, run_aa_null, run_drift_arms, save_drift_log
from tichu_eval.drift_metrics import summarise
from tichu_eval.full_position_pool import generate_full_position_pool


def _log(nets, n=8, seed=0, **kw):
    subject, bc = nets
    return run_drift_arms(subject, bc, generate_full_position_pool(seed=seed, n=n),
                          device="cpu", **kw)


def test_both_arms_cover_every_deal_in_both_halves(tiny_nets):
    log = _log(tiny_nets)
    counts = log.rounds.groupby(["arm", "half"]).size().to_dict()
    assert counts == {("bc", 0): 8, ("bc", 1): 8, ("subject", 0): 8, ("subject", 1): 8}


def test_subject_seats_flip_between_halves(tiny_nets):
    log = _log(tiny_nets)
    for _, r in log.rounds.iterrows():
        assert r.subject_team == r.half
    rows = log.decisions
    assert (rows.is_subject == (rows.seat % 2 == rows.half)).all()


def test_bc_arm_reads_one_game_from_both_teams(tiny_nets):
    log = _log(tiny_nets)
    bc = log.rounds[log.rounds.arm == "bc"]
    h0 = bc[bc.half == 0].set_index("deal")
    h1 = bc[bc.half == 1].set_index("deal")
    assert (h0.total_0 == h1.total_0).all() and (h0.out_order == h1.out_order).all()


def test_the_subject_arm_is_two_different_games(tiny_nets):
    log = _log(tiny_nets, n=20)
    s = log.rounds[log.rounds.arm == "subject"]
    h0 = s[s.half == 0].set_index("deal")
    h1 = s[s.half == 1].set_index("deal")
    assert (h0.out_order != h1.out_order).any()


def test_runs_are_deterministic_and_chunking_changes_nothing(tiny_nets):
    a = _log(tiny_nets, n=10)
    b = _log(tiny_nets, n=10, chunk=3)
    pd.testing.assert_frame_equal(a.rounds, b.rounds)
    pd.testing.assert_frame_equal(a.decisions, b.decisions)


def test_aa_null_run_plays_bc_on_two_disjoint_deal_sets(tiny_nets):
    _, bc = tiny_nets
    # Pool seed s deals `s + i`, so a disjoint second set starts at s + n.
    a = generate_full_position_pool(seed=0, n=6)
    b = generate_full_position_pool(seed=6, n=6)
    log = run_aa_null(bc, a, b, device="cpu")
    assert set(log.rounds.arm) == {"bc", "subject"}
    ref_a = run_drift_arms(None, bc, a, device="cpu").rounds
    ref_b = run_drift_arms(None, bc, b, device="cpu").rounds
    cols = ["deal", "half", "total_0", "total_1"]
    got_bc = log.rounds[log.rounds.arm == "bc"][cols].reset_index(drop=True)
    got_s = log.rounds[log.rounds.arm == "subject"][cols].reset_index(drop=True)
    assert got_bc.equals(ref_a[cols].reset_index(drop=True))
    assert got_s.equals(ref_b[cols].reset_index(drop=True))


def test_aa_null_run_finds_no_drift(tiny_nets):
    # The acceptance gate: the same policy on two deal sets must produce no
    # Benjamini–Hochberg survivors and CIs that mostly cover 0.
    _, bc = tiny_nets
    log = run_aa_null(bc, generate_full_position_pool(seed=0, n=300),
                      generate_full_position_pool(seed=300, n=300), device="cpu")
    s = summarise(log, n_boot=300, seed=0, floor=50)
    d = s[(s.arm == "delta") & ~s.suppressed]
    assert len(d) >= 20
    assert not d.bh_survives.any()
    covers = (d.rate_lo <= 0) & (d.rate_hi >= 0)
    assert covers.mean() >= 0.9


def test_a_saved_log_reloads_to_the_same_summary(tiny_nets, tmp_path):
    # Re-analysis without replay is the point of logging: a log read back from
    # Parquet must summarise exactly like the in-memory one.
    log = _log(tiny_nets, n=12)
    save_drift_log(log, tmp_path)
    back = load_drift_log(tmp_path)
    a = summarise(log, n_boot=50, seed=0, floor=0)
    b = summarise(back, n_boot=50, seed=0, floor=0)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)

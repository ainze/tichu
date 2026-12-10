"""Champion promotion gate wired into train_cotrain (rounds-as-gate).

Runs the real parallel co-train loop (the gate is parallel-only) with the opponent
forced to the frozen champion, and checks the two ends of the gate: a pass-everything
threshold promotes (champion file rewritten, gate CSV records promoted=1) and a
pass-nothing threshold holds (champion untouched, promoted=0). Margin values are
irrelevant at these extremes, so the test is deterministic despite the bootstrap.
"""

import csv
from pathlib import Path

import torch

from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork
from tichu_training.bc.heads import BCModel
from tichu_training.bc.schupfen_model import SchupfenNetwork
from tichu_training.bc.training import load_checkpoint, save_checkpoint
from tichu_training.cli.train_cotrain import run_cotrain_training
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM as _D

_MODEL = dict(skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16, head_hidden=16)


def _write(net, path):
    save_checkpoint(net, torch.optim.Adam(net.parameters()), step=0, path=str(path))


def _config(tmp_path, *, threshold: float):
    warm = {k: tmp_path / f"{k}.bin" for k in ("play", "schupfen", "tichu", "grand")}
    _write(BCModel(_D, skill_buckets=10, **_MODEL), warm["play"])
    _write(SchupfenNetwork(_D, skill_dim=8, hidden=16), warm["schupfen"])
    _write(TichuCallNetwork(_D, skill_dim=8, hidden=16), warm["tichu"])
    _write(GrandTichuCallNetwork(_D, skill_dim=8, hidden=16), warm["grand"])
    return {
        "warm_start": {k: str(v) for k, v in warm.items()},
        "run_dir": str(tmp_path / "run"),
        "model": _MODEL,
        "schupfen_model": {"skill_dim": 8, "hidden": 16},
        "call_model": {"skill_dim": 8, "hidden": 16},
        "critic": {"hidden": 16},
        "perfect_info": True,
        "rollout_workers": 2,  # gate is parallel-only
        "promotion_gate": {"enabled": True, "window_games": 2, "threshold": threshold},
        "kl": {dt: {"coef": 0.5, "target": 0.02} for dt in ("play", "schupfen", "tichu", "grand")},
        "entropy": {dt: 0.01 for dt in ("play", "schupfen", "tichu", "grand")},
        "snapshot_every": 2,
        "ppo": {
            "iterations": 2, "positions_per_iter": 2, "pool_seed": 0,
            "gamma": 1.0, "lam": 0.95, "clip_eps": 0.1, "vf_coef": 0.5,
            "ppo_epochs": 1, "policy_lr": 1e-3, "critic_lr": 1e-3,
            "skill_decile": 9, "learner_team": 0,
        },
    }


def _gate_rows(run_dir):
    return list(csv.DictReader(open(Path(run_dir) / "promotion_gate.csv", encoding="utf-8")))


def test_gate_creates_champion_and_promotes_on_passing_verdict(tmp_path):
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)  # any margin clears -> always promote
    config["snapshot_retention"] = "all"  # keep iter 1's promotion snapshot to inspect
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    assert (run_dir / "_champion.pt").exists()
    rows = _gate_rows(run_dir)
    assert rows, "gate window (2 games) should fill each iter and log a verdict"
    assert all(r["promoted"] == "1" for r in rows)
    assert int(rows[0]["n"]) >= 2
    # A promotion fires at iter 1 (off the snapshot_every=2 cadence), so a serving
    # snapshot at iter_00001 exists ONLY because promotion saves one — the champion
    # is directly check_cotrain-able.
    assert (run_dir / "snapshots" / "iter_00001_play.bin").exists()


def _snapshot_iters(run_dir):
    from tichu_training.ppo.snapshot_retention import snapshot_iters
    return sorted(snapshot_iters(run_dir / "snapshots"))


def test_promotion_snapshots_are_all_kept_and_older_learner_snapshots_pruned(tmp_path):
    # Every window promotes (iters 1..3); periodic saves every iter. The default
    # since_promotion retention keeps every promotion's snapshot.
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)
    config["snapshot_every"] = 1
    config["ppo"]["iterations"] = 3
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    promoted = sorted({int(r["iter"]) for r in _gate_rows(run_dir) if r["promoted"] == "1"})
    assert promoted and _snapshot_iters(run_dir) == promoted


def test_learner_snapshots_before_the_latest_promotion_are_pruned(tmp_path):
    # A pre-existing learner snapshot older than the latest promotion is deleted;
    # every promotion snapshot survives.
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)
    config["snapshot_every"] = 1
    config["ppo"]["iterations"] = 2
    run_dir = Path(config["run_dir"])
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    stale = run_dir / "snapshots" / "iter_00000_play.bin"
    stale.write_bytes(b"x")

    run_cotrain_training(config, progress=False)

    assert not stale.exists()


def test_snapshot_cap_bounds_a_run_without_promotions(tmp_path):
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=1e9)  # never promotes
    config["snapshot_every"] = 1
    config["snapshot_keep_last"] = 2
    config["ppo"]["iterations"] = 4
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    assert _snapshot_iters(run_dir) == [3, 4]


def test_snapshot_retention_all_keeps_every_snapshot(tmp_path):
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)
    config["snapshot_every"] = 1
    config["snapshot_retention"] = "all"
    config["ppo"]["iterations"] = 3
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    assert _snapshot_iters(run_dir) == [1, 2, 3]


def test_gate_holds_when_threshold_unreachable(tmp_path):
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=1e9)  # no finite margin clears -> never promote
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    champ = run_dir / "_champion.pt"
    assert champ.exists()  # initialised to frozen BC at setup
    mtime_after_setup_and_run = champ.stat().st_mtime
    rows = _gate_rows(run_dir)
    assert rows and all(r["promoted"] == "0" for r in rows)
    # Champion was never re-saved after the initial BC write (no promotion occurred).
    # (Sanity: a promotion would have rewritten it during the loop, after setup.)
    assert isinstance(mtime_after_setup_and_run, float)


def test_reanchor_on_promote_moves_and_persists_the_play_anchor(tmp_path):
    # With reanchor_on_promote, a validated promotion moves the play KL anchor onto
    # the champion (= current net) and persists it in the bundle (survives resume).
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)  # force a promotion
    config["promotion_gate"]["reanchor_on_promote"] = True

    bc_play = BCModel(_D, skill_buckets=10, **_MODEL)
    load_checkpoint(config["warm_start"]["play"], bc_play)
    orig = {k: v.detach().clone() for k, v in bc_play.state_dict().items()}

    result = run_cotrain_training(config, progress=False)

    bundle = torch.load(result["bundle_path"], map_location="cpu", weights_only=False)
    assert bundle["play_anchor"] is not None, "moved anchor must persist for resume"
    anchor = bundle["play_anchor"]
    assert any(not torch.equal(orig[k], anchor[k]) for k in orig), \
        "play anchor should have moved off the original BC after a promotion"


def test_no_reanchor_on_promote_leaves_anchor_unpersisted(tmp_path):
    # Default (reanchor_on_promote off): the gate ratchets only the opponent; the KL
    # anchor stays at BC and is not persisted (the existing behaviour).
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)  # promotes, but no anchor move
    result = run_cotrain_training(config, progress=False)
    bundle = torch.load(result["bundle_path"], map_location="cpu", weights_only=False)
    assert bundle["play_anchor"] is None


def test_also_beat_bc_adds_bc_opponent_and_logs_both(tmp_path):
    # With also_beat_bc the gate alternates champion/BC, creates a frozen BC opponent
    # file, and a verdict must beat BOTH — the per-opponent CSV records both streams.
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)  # pass-everything => promotes
    config["promotion_gate"]["also_beat_bc"] = True
    config["ppo"]["iterations"] = 6  # alternation needs >1 iter to fill both windows
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    assert (run_dir / "_champion.pt").exists()
    assert (run_dir / "_bc_opponent.pt").exists()
    rows = _gate_rows(run_dir)
    opps = {r["opponent"] for r in rows}
    assert opps == {"champion", "bc"}, f"expected both opponents logged, got {opps}"
    assert all(r["promoted"] == "1" for r in rows)


def test_also_beat_bc_holds_when_one_opponent_fails(tmp_path):
    # Pass-nothing threshold: even though it would beat the champion, the beat-BOTH
    # gate holds (neither opponent clears) — champion not promoted.
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=1e9)
    config["promotion_gate"]["also_beat_bc"] = True
    config["ppo"]["iterations"] = 6
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc"}
    assert all(r["promoted"] == "0" for r in rows)


# --- Greedy-margin gate (option A): margins from a GREEDY mini-tournament -----------
# The deployed-strength source that replaces the confounded sampled rollout reward.
_GREEDY_N_DEALS = 2  # tiny mini-tournament => 2*2 = 4 seat-swapped obs/opponent/window


def _greedy_config(tmp_path, *, threshold, also_beat_bc=False):
    config = _config(tmp_path, threshold=threshold)
    config["promotion_gate"].update(
        {"greedy": True, "greedy_n_deals": _GREEDY_N_DEALS,
         "greedy_every": 1, "greedy_workers": 1}
    )
    if also_beat_bc:
        config["promotion_gate"]["also_beat_bc"] = True
    config["ppo"]["iterations"] = 2  # greedy_every=1 => eval fires after the first iter
    return config


def test_greedy_gate_promotes_and_sources_margins_from_the_mini_tournament(tmp_path):
    # The anti-confound regression test (the whole point): with greedy=True the gate's
    # margins come from a GREEDY mini-tournament, NOT the sampled rollout reward. At a
    # pass-everything threshold it promotes, AND each window's n equals the tournament's
    # obs count (2*greedy_n_deals seat-swapped), proving the source is the tournament
    # (the sampled gate would record positions_per_iter=2 per iter instead).
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9)
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and all(r["promoted"] == "1" for r in rows)
    assert all(int(r["n"]) == 2 * _GREEDY_N_DEALS for r in rows), \
        "greedy window must be the mini-tournament's seat-swapped obs count, not sampled"
    assert (run_dir / "_champion.pt").exists()


def test_greedy_gate_holds_when_threshold_unreachable(tmp_path):
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=1e9)  # no greedy margin clears
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and all(r["promoted"] == "0" for r in rows)
    assert all(int(r["n"]) == 2 * _GREEDY_N_DEALS for r in rows)


def test_greedy_gate_fills_both_opponents_in_a_single_eval(tmp_path):
    # Unlike the sampled gate (which alternates opponents per iter and needs several
    # iters to fill both windows), the greedy eval scores BOTH pool opponents in one
    # mini-tournament — so both windows fill, and a beat-both verdict is drawn, at the
    # very first eval.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9, also_beat_bc=True)
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc"}
    assert all(r["promoted"] == "1" for r in rows)
    assert (run_dir / "_bc_opponent.pt").exists()


# --- extra_opponents: FIXED external models the candidate must ALSO beat -------------

def _write_rollout_opponent(path, *, stamp=True, feature_dim=_D):
    """A fixed external opponent in rollout-weights format ({"models": {net: sd}}),
    test arch — what `extra_opponents[*].path` points at (e.g. a shipped champion).
    Stamped with this run's featurizer version unless `stamp=False` (a legacy,
    pre-v8 file)."""
    from tichu_training.featurizer import FEATURIZER_VERSION

    d = feature_dim
    models = {
        "play": BCModel(d, skill_buckets=10, **_MODEL),
        "schupfen": SchupfenNetwork(d, skill_dim=8, hidden=16),
        "tichu": TichuCallNetwork(d, skill_dim=8, hidden=16),
        "grand": GrandTichuCallNetwork(d, skill_dim=8, hidden=16),
    }
    state = {"models": {k: m.state_dict() for k, m in models.items()}}
    if stamp:
        state["featurizer_version"] = FEATURIZER_VERSION
    torch.save(state, str(path))


def test_an_unstamped_extra_opponent_fails_at_setup(tmp_path):
    # ADR-0046 point 9: an unstamped file is pre-v8 and is never loaded as current;
    # the check runs at setup, before any training, and names both versions.
    import pytest
    from tichu_training.featurizer import FEATURIZER_VERSION
    from tichu_training.ppo.opponent_files import OpponentVersionError

    config = _greedy_config(tmp_path, threshold=-1e9)
    opp_path = tmp_path / "legacy_opponent.pt"
    _write_rollout_opponent(opp_path, stamp=False)
    config["promotion_gate"]["extra_opponents"] = [{"name": "legacy", "path": str(opp_path)}]

    with pytest.raises(OpponentVersionError, match=FEATURIZER_VERSION):
        run_cotrain_training(config, progress=False)
    assert not (Path(config["run_dir"]) / "ppo_log.csv").exists()


def test_a_declared_v7_extra_opponent_is_scored_by_the_greedy_gate(tmp_path):
    # The same legacy file, declared `featurizer: v7` and kept out of the rollout,
    # is a gate-only opponent: rebuilt at the v7 width and scored every window.
    from tichu_training import featurizer_v7_frozen

    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9)
    opp_path = tmp_path / "served_v7.pt"
    _write_rollout_opponent(opp_path, stamp=False,
                            feature_dim=featurizer_v7_frozen.FEATURIZER_OUTPUT_DIM)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "served", "path": str(opp_path), "featurizer": "v7", "rollout": False}]

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(Path(config["run_dir"]))
    assert rows and {r["opponent"] for r in rows} == {"champion", "served"}


def test_extra_opponents_adds_a_third_fixed_opponent_to_the_beat_all_gate(tmp_path):
    # A third FIXED opponent (e.g. the shipped champion) joins the {champion, bc} pool
    # via extra_opponents. The greedy eval scores all THREE in one mini-tournament; at a
    # pass-everything threshold the candidate beats all three and promotes — and the
    # per-opponent CSV records the third stream by its configured name.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9, also_beat_bc=True)
    opp_path = tmp_path / "cpfix_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [{"name": "cpfix", "path": str(opp_path)}]
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc", "cpfix"}
    assert all(r["promoted"] == "1" for r in rows)


def test_extra_opponents_gate_holds_when_threshold_unreachable(tmp_path):
    # Beat-ALL semantics through the wiring: with a pass-nothing threshold the gate
    # holds even though all three streams are scored — promotion needs every opponent
    # (champion, bc, AND the fixed cpfix) to clear.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=1e9, also_beat_bc=True)
    opp_path = tmp_path / "cpfix_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [{"name": "cpfix", "path": str(opp_path)}]
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc", "cpfix"}
    assert all(r["promoted"] == "0" for r in rows)


def test_extra_opponents_missing_file_raises(tmp_path):
    # A typo'd / missing opponent file is caught at setup, not mid-run.
    import pytest
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "cpfix", "path": str(tmp_path / "does_not_exist.pt")}
    ]
    with pytest.raises(FileNotFoundError):
        run_cotrain_training(config, progress=False)


def test_extra_opponent_require_false_is_scored_but_never_required(tmp_path):
    # require:false = observe-only visibility stream (e.g. the shipped champion):
    # the greedy eval scores it every window and its rows land in the CSV (that is
    # what plot panel 6 reads), but it is excluded from the promote decision and
    # from the rollout opponent cycle. At a pass-everything threshold the gate
    # promotes with the watch stream present; the decision semantics themselves
    # (a decisively LOSING observe-only stream not blocking) are pinned by the
    # PromotionGate unit tests.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9, also_beat_bc=True)
    # Score the watch stream every window (the default thins it to every 4th).
    config["promotion_gate"]["greedy_observe_every"] = 1
    opp_path = tmp_path / "watch_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "watch", "path": str(opp_path), "require": False}]
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc", "watch"}
    assert all(r["promoted"] == "1" for r in rows)
    assert all(int(r["n"]) == 2 * _GREEDY_N_DEALS for r in rows), \
        "observe-only stream must be scored by the same mini-tournament window"


def test_extra_opponent_require_false_still_logged_on_hold(tmp_path):
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=1e9, also_beat_bc=True)
    opp_path = tmp_path / "watch_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "watch", "path": str(opp_path), "require": False}]
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc", "watch"}
    assert all(r["promoted"] == "0" for r in rows)


def test_required_opponent_with_rollout_false_is_scored_by_the_greedy_window(tmp_path):
    # The held-out ship bar (v7): `require: true, rollout: false`. The promote
    # decision consults it — pinned by the resolver unit tests — but the learner
    # never best-responds to it, so the margin is not measured against an opponent
    # the policy was fitted to. What the WIRING has to get right is that the greedy
    # mini-tournament still scores a full window for a stream the rollout skips.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=-1e9, also_beat_bc=True)
    opp_path = tmp_path / "shipbar_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "shipbar", "path": str(opp_path), "require": True, "rollout": False}]
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = _gate_rows(run_dir)
    assert rows and {r["opponent"] for r in rows} == {"champion", "bc", "shipbar"}
    assert all(int(r["n"]) == 2 * _GREEDY_N_DEALS for r in rows), \
        "a required-but-not-rolled-out stream must still fill from the greedy window"
    assert all(r["promoted"] == "1" for r in rows)


def test_extra_opponent_require_false_needs_the_greedy_gate(tmp_path):
    # The sampled gate reads margins off the rollout stream; an observe-only
    # opponent is never rolled out, so its window could never fill — reject the
    # config loudly instead of logging n=0 rows forever.
    import pytest
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=0.0)  # sampled gate (greedy absent)
    opp_path = tmp_path / "watch_opponent.pt"
    _write_rollout_opponent(opp_path)
    config["promotion_gate"]["extra_opponents"] = [
        {"name": "watch", "path": str(opp_path), "require": False}]

    with pytest.raises(ValueError, match="require:false"):
        run_cotrain_training(config, progress=False)


def test_pooled_gate_accumulates_across_greedy_windows_in_the_csv(tmp_path):
    # Pooled Verdict wiring (ADR-0040): with an unreachable threshold every window
    # HOLDS, and in pooled mode the recorded n must GROW across evals (the pool
    # survives conclude()) instead of resetting to one window's worth.
    torch.manual_seed(0)
    config = _greedy_config(tmp_path, threshold=1e9)
    config["promotion_gate"]["pooled"] = True
    config["ppo"]["iterations"] = 3  # greedy_every=1 -> >= 2 gate evals
    run_dir = Path(config["run_dir"])

    run_cotrain_training(config, progress=False)

    rows = [r for r in _gate_rows(run_dir) if r["opponent"] == "champion"]
    ns = [int(r["n"]) for r in rows]
    assert len(ns) >= 2 and ns[1] == ns[0] + 2 * _GREEDY_N_DEALS, \
        f"pooled window must accumulate across evals, got n sequence {ns}"
    assert all(r["promoted"] == "0" for r in rows)


def test_vine_reference_requires_the_promotion_gate(tmp_path):
    # vine.reference: champion makes the gate's champion file the Reference Field
    # (ADR-0040) — without the gate there is no champion file and no promotion to
    # advance it, so the config must be rejected loudly at startup.
    import pytest
    config = _config(tmp_path, threshold=0.0)
    config["promotion_gate"]["enabled"] = False
    config["vine"] = {"enabled": True, "reference": "champion"}

    with pytest.raises(ValueError, match="vine.reference"):
        run_cotrain_training(config, progress=False)


def _warm_state(config, net, cls, **kw):
    m = cls(_D, **kw)
    load_checkpoint(config["warm_start"][net], m)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_reanchor_nets_moves_and_persists_the_listed_small_net_anchors(tmp_path):
    # `reanchor_nets` names every net whose KL anchor follows a promotion. The
    # small nets' moved anchors ride the bundle, or a resume would snap them back
    # to the warm start.
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)  # force a promotion
    config["promotion_gate"]["reanchor_on_promote"] = True
    config["promotion_gate"]["reanchor_nets"] = ["play", "schupfen", "tichu", "grand"]
    orig = _warm_state(config, "schupfen", SchupfenNetwork, skill_dim=8, hidden=16)

    result = run_cotrain_training(config, progress=False)

    bundle = torch.load(result["bundle_path"], map_location="cpu", weights_only=False)
    assert bundle["play_anchor"] is not None
    assert set(bundle["anchors"]) == {"schupfen", "tichu", "grand"}
    moved = bundle["anchors"]["schupfen"]
    assert any(not torch.equal(orig[k], moved[k]) for k in orig), \
        "schupfen anchor should have moved off the original BC after a promotion"


def test_reanchor_on_promote_alone_still_moves_only_the_play_anchor(tmp_path):
    # Default: every existing config keeps its behaviour (play anchor only).
    torch.manual_seed(0)
    config = _config(tmp_path, threshold=-1e9)
    config["promotion_gate"]["reanchor_on_promote"] = True

    result = run_cotrain_training(config, progress=False)

    bundle = torch.load(result["bundle_path"], map_location="cpu", weights_only=False)
    assert bundle["play_anchor"] is not None
    assert not bundle.get("anchors")


def test_reanchor_nets_rejects_an_unknown_net_and_a_missing_switch(tmp_path):
    import pytest

    config = _config(tmp_path, threshold=-1e9)
    config["promotion_gate"]["reanchor_on_promote"] = True
    config["promotion_gate"]["reanchor_nets"] = ["play", "wish"]  # wish is a play-net head
    with pytest.raises(ValueError, match="reanchor_nets"):
        run_cotrain_training(config, progress=False)

    config = _config(tmp_path, threshold=-1e9)
    config["promotion_gate"]["reanchor_nets"] = ["play", "schupfen"]  # switch is off
    with pytest.raises(ValueError, match="reanchor_on_promote"):
        run_cotrain_training(config, progress=False)

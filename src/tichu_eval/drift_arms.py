"""Behavioral Drift Benchmark — the Fixed-Opponent arms.

Two arms over the same Pool deals, both played in the Rust engine, which writes
every Decision and Round row (`rust/core/src/drift.rs`):

* **subject** — Subject+Subject vs BC+BC, every deal played twice with Seat-Swap
  (half 0: Subject in seats 0/2; half 1: Subject in seats 1/3).
* **bc** — BC+BC vs BC+BC. With greedy agents both Seat-Swap halves are the *same
  game*, so it is played once and read from both teams: half 0 measures team 0,
  half 1 measures team 1. That halves the BC arm's cost and keeps both arms row
  for row alike for the paired statistics.

Only the Subject team's seats (`is_subject`) are read by metrics — the opponents
are identical in both arms, so any Δ is the Subject's own behavior. Agents are
greedy exports given as their `ml` factory kwargs, forwarded in batches as in
`rust_match`. See GLOSSARY.md §"Behavioral Drift Benchmark".
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tichu_eval.rust_match import _forward, _table_inputs, load_match_nets


@dataclass
class DriftLog:
    """The benchmark's raw recording: one row per Decision, one per Round, each
    tagged with its `arm` ("subject" / "bc"), `deal` and Seat-Swap `half`."""

    decisions: pd.DataFrame
    rounds: pd.DataFrame


_HALF_SEATS = {0: (0, 2), 1: (1, 3)}


def _round_row(o: dict, *, deal: int, half: int, subject_team: int) -> dict:
    out = tuple(o["out_order"])
    slam = len(out) >= 2 and out[0] % 2 == out[1] % 2
    return {
        "deal": deal, "half": half, "subject_team": subject_team,
        "total_0": o["totals"][0], "total_1": o["totals"][1],
        "call_bonus_0": o["call_bonus"][0], "call_bonus_1": o["call_bonus"][1],
        "grand_callers": tuple(o["grand_callers"]), "tichu_callers": tuple(o["tichu_callers"]),
        "out_order": out, "slam_team": out[0] % 2 if slam else None,
        "tricks_won": None if o["tricks_won"] is None else tuple(o["tricks_won"]),
        "tricks_total": o["tricks_total"],
        "wish_fulfilled": o["wish_fulfilled"],
        "mahjong_played": o["mahjong_played"], "dragon_played": o["dragon_played"],
    }


def _decision_rows(rows, *, deal: int, half: int, subject, extra: dict) -> list[dict]:
    out = []
    for r in rows:
        seat = r.pop("seat")
        kind = r.pop("kind")
        out.append({"deal": deal, "half": half, "seat": seat, "team": seat % 2,
                    "is_subject": seat in subject, "kind": kind, **r, **extra})
    return out


def _play(nets, hands, prefixes, scores, agents, skill_decile):
    import tichu_rust

    rs = tichu_rust.load()
    table = rs.Table(hands, prefixes, scores, agents)
    while True:
        asks = table.asks()
        if not asks:
            break
        table.answer([_forward(nets[agent], net, x, mask, skill_decile)
                      for net, agent, _rounds, x, mask in asks])
    return [table.drift(i) for i in range(len(hands))]


def run_drift_arms(subject: dict | None, bc: dict, positions, *, first_deal: int = 0,
                        device: str = "cuda", chunk: int = 2048, progress=None) -> DriftLog:
    """The two Fixed-Opponent arms, `ml` agent kwargs: the subject arm in both
    Seat-Swap halves, and the BC arm played once and read from both teams.
    `subject=None` plays the BC arm alone (the A/A Null Run's building block)."""
    skill = int(bc.get("skill_decile", 9))
    if subject is not None and int(subject.get("skill_decile", 9)) != skill:
        raise ValueError("the Rust drift arms ask every net at one Skill Decile; "
                         f"subject {subject.get('skill_decile')} != bc {skill}")
    bc_nets = load_match_nets(**bc, device=device)
    sub_nets = None if subject is None else load_match_nets(**subject, device=device)
    decisions: list[dict] = []
    rounds: list[dict] = []
    for lo in range(0, len(positions), chunk):
        part = positions[lo:lo + chunk]
        hands, prefixes, scores, _ = _table_inputs(part)
        hands, prefixes, scores = hands[::2], prefixes[::2], scores[::2]   # one per Position
        n = len(part)
        if sub_nets is not None:
            # Half 0: the Subject in seats 0/2 (agent 0), half 1: in seats 1/3.
            agents = [(0, 1, 0, 1)] * n + [(1, 0, 1, 0)] * n
            played = _play((sub_nets, bc_nets), hands * 2, prefixes * 2, scores * 2, agents, skill)
            for half in (0, 1):
                seats = _HALF_SEATS[half]
                for i in range(n):
                    rows, o = played[half * n + i]
                    deal = first_deal + lo + i
                    decisions.extend(_decision_rows(rows, deal=deal, half=half, subject=seats,
                                                    extra={"arm": "subject"}))
                    rounds.append({**_round_row(o, deal=deal, half=half, subject_team=seats[0] % 2),
                                   "arm": "subject"})
        played = _play((bc_nets,), hands, prefixes, scores, [(0, 0, 0, 0)] * n, skill)
        for i in range(n):
            rows, o = played[i]
            deal = first_deal + lo + i
            for half in (0, 1):
                seats = _HALF_SEATS[half]
                decisions.extend(_decision_rows([dict(r) for r in rows], deal=deal, half=half,
                                                subject=seats, extra={"arm": "bc"}))
                rounds.append({**_round_row(o, deal=deal, half=half, subject_team=seats[0] % 2),
                               "arm": "bc"})
        if progress is not None:
            progress(n)
    return _order(DriftLog(decisions=pd.DataFrame(decisions), rounds=pd.DataFrame(rounds)))


def _order(log: DriftLog) -> DriftLog:
    """Rows in the Python recorder's order: by deal, the subject arm's halves
    then the BC arm's."""
    arm = {"subject": 0, "bc": 1}
    def sort(df):
        if df.empty:
            return df
        key = df["deal"] * 4 + df["arm"].map(arm) * 2 + df["half"]
        return df.assign(_k=key).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
    return DriftLog(decisions=sort(log.decisions), rounds=sort(log.rounds))


def run_aa_null(bc: dict, positions_a, positions_b, *, device: str = "cuda") -> DriftLog:
    """The A/A Null Run: the BC arm on two disjoint deal sets, the second relabelled
    as the subject."""
    if len(positions_a) != len(positions_b):
        raise ValueError("the A/A arms need equally many deals to pair by index")
    a = run_drift_arms(None, bc, positions_a, device=device)
    b = run_drift_arms(None, bc, positions_b, device=device)
    return DriftLog(
        decisions=pd.concat([a.decisions, b.decisions.assign(arm="subject")], ignore_index=True),
        rounds=pd.concat([a.rounds, b.rounds.assign(arm="subject")], ignore_index=True),
    )


_TUPLE_COLUMNS = ("out_order", "tricks_won", "grand_callers", "tichu_callers")


def save_drift_log(log: DriftLog, directory) -> None:
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    log.decisions.to_parquet(directory / "decisions.parquet", index=False)
    log.rounds.to_parquet(directory / "rounds.parquet", index=False)


def load_drift_log(directory) -> DriftLog:
    from pathlib import Path

    directory = Path(directory)
    rounds = pd.read_parquet(directory / "rounds.parquet")
    for col in _TUPLE_COLUMNS:
        if col in rounds:
            # None stays None (a replayed human Round has no Trick attribution).
            rounds[col] = rounds[col].map(lambda v: None if v is None else tuple(int(x) for x in v))
    return DriftLog(decisions=pd.read_parquet(directory / "decisions.parquet"), rounds=rounds)

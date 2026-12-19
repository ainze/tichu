"""Behavioral Drift Benchmark — the human reference, from replayed BSW games.

Each human Round is replayed in Rust (`tichu_rs.drift_bsw`) and every Decision
is logged by the SAME row code as the agents' Rounds, so a human rate has exactly
the agents' definition. The result is a `DriftLog` with its own `arm`
name, shaped like the BC arm: every measured team is one `half` (half = team),
so every metric runs on it unchanged.

It is a **reference, not an arm**: humans play different deals against human
opponents, so there is no pairing, no Δ and no BH — `drift_stats.summarise_reference`
gives each rate a CI bootstrapped by Game (the same players recur within one).
Known gaps versus the agent arms, stated in the report:

* human Bomb Windows (ADR-0045) are not logged: a BSW log shows a window only
  when the bomb was taken, never a decline, so there is no exposure to rate;
* Trick attribution is unavailable from the replay (`tricks_won` is None);
* humans see the game score, so they are not score-blind.

The replay pre-populates every Tichu caller from the start of the Round. A
recorder reading that directly would show a partner as "called" before they
called, so callers are re-added in the order their call lines appear.
"""
from __future__ import annotations

import pandas as pd

from tichu_eval.drift_arms import DriftLog, _decision_rows, _round_row

_TARGET = 1000


def human_log(games, *, name: str, n_rounds: int, decile_of: dict | None = None,
              min_decile: int | None = None) -> DriftLog:
    """Log up to `n_rounds` human Rounds from an iterable of `ParsedGame`s.

    With `min_decile`, a team is measured only when BOTH partners' Skill Decile
    (`decile_of[handle]`; anonymous seats never qualify) is at least that — the
    filter runs on handles before any replay, so a rare stratum stays cheap.
    Every row carries the Game it came from (`game`, `round_index`) and each
    Round the Game's real length in Rounds (`game_length`, NaN if the Game never
    reached 1000) for the Rounds-per-Game reference."""
    import tichu_rust
    from tichu_training.bsw.records import rounds_with_start_scores
    from tichu_training.bsw.rust_replay import _bits, round_input

    rs = tichu_rust.load()
    decisions: list[dict] = []
    rounds: list[dict] = []
    deal = 0
    for game in games:
        length = _game_length(game)
        for parsed, start in rounds_with_start_scores(game):
            teams = _teams(parsed, decile_of, min_decile)
            if not teams:
                continue
            try:
                inp = round_input(parsed, start)
            except ValueError:
                continue
            got = rs.drift_bsw([(inp, [_bits(h) for h in parsed.pre_deal_hands],
                                 tuple(parsed.ergebnis), sum(1 << s for s in parsed.tichu_callers))])[0]
            if got is None:
                continue
            rows, o = got
            extra = {"arm": name, "game": game.game_id, "round_index": parsed.round_index}
            for team in teams:
                subject = frozenset((team, team + 2))
                decisions.extend(_decision_rows([dict(r) for r in rows], deal=deal, half=team,
                                                subject=subject, extra=extra))
                rounds.append({**_round_row(o, deal=deal, half=team, subject_team=team),
                               **extra, "game_length": length})
            deal += 1
            if deal >= n_rounds:
                return DriftLog(decisions=pd.DataFrame(decisions), rounds=pd.DataFrame(rounds))
    return DriftLog(decisions=pd.DataFrame(decisions), rounds=pd.DataFrame(rounds))


def _teams(parsed, decile_of, min_decile) -> tuple[int, ...]:
    if min_decile is None:
        return (0, 1)
    def strong(seat):
        handle = parsed.handles[seat]
        return bool(handle) and (decile_of or {}).get(handle, -1) >= min_decile
    return tuple(t for t in (0, 1) if strong(t) and strong(t + 2))


def _game_length(game) -> float:
    t0 = t1 = 0
    for i, r in enumerate(game.rounds, start=1):
        t0 += r.ergebnis[0]
        t1 += r.ergebnis[1]
        if max(t0, t1) >= _TARGET and t0 != t1:
            return float(i)
    return float("nan")

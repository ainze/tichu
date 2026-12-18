"""The BSW replay on the Rust engine (ADR-0050 phase 5).

`tichu_rs.replay_bsw` is a port of `bsw.replay.replay_round`: the same lenient
rules (left-out passes, Dragon gives and Wish declines, passes that are no
Decision, bombs out of turn and after the closing Pass), stepped in Rust, with
the Feature Vector, target and legal mask of every Decision computed there too.
This module turns parsed Rounds into its input and its output into the rows
`ParquetBCDataset` yields.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from tichu_training.cards.slots import card_slot
from tichu_training.bsw.records import (
    ParsedGame, ParsedRound, pre_schupfen_tichu_callers, rounds_with_start_scores,
)

_LINE_CODES = {"tichu": 0, "grand_tichu": 1, "pass": 2, "play": 3, "wish": 4, "dragon_give": 5}
# `kind` codes of `replay_bsw` rows -> BC decision types (Schupfen rows are not BC's).
DECISION_TYPES = {0: "play", 1: "wish", 2: "dragon_assignment"}


def _bits(cards) -> int:
    out = 0
    for c in cards:
        out |= 1 << card_slot(c)
    return out


def _seats(seats) -> int:
    return sum(1 << s for s in seats)


def _slot(card) -> int:
    return 255 if card is None else card_slot(card)


def round_input(parsed: ParsedRound, start_scores: tuple[int, int]) -> tuple:
    """One Round as `tichu_rs.replay_bsw` takes it."""
    lines = []
    for a in parsed.plays:
        code = _LINE_CODES.get(a.kind)
        if code is None:
            raise ValueError(f"cannot replay a {a.kind!r} line")
        arg = 0
        if a.kind == "wish":
            arg = a.wish_rank or 0
        elif a.kind == "dragon_give":
            arg = -1 if a.dragon_target is None else a.dragon_target
        lines.append((code, a.player, _bits(a.cards) if a.kind == "play" else 0, arg))
    return (
        [_bits(h) for h in parsed.start_hands],
        tuple(start_scores),
        _seats(parsed.grand_tichu_callers),
        _seats(pre_schupfen_tichu_callers(parsed)),
        [(_slot(s.schupfen_to_next), _slot(s.schupfen_to_partner), _slot(s.schupfen_to_previous))
         for s in parsed.schupfen],
        lines,
    )


def replay_game_rust(game: ParsedGame, *, only_rounds=None) -> Iterator[tuple[ParsedRound, tuple[int, int], object]]:
    """`replay.replay_game` on Rust: yields (parsed_round, start_scores, result)
    with `result` the `replay_bsw` dict, or a str when the Round failed."""
    import tichu_rust

    rs = tichu_rust.load()
    rounds = [(r, s) for r, s in rounds_with_start_scores(game)
              if only_rounds is None or r.round_index in only_rounds]
    inputs, ok = [], []
    for r, s in rounds:
        try:
            inputs.append(round_input(r, s))
            ok.append(True)
        except ValueError:
            ok.append(False)
    results = iter(rs.replay_bsw(inputs))
    for (r, s), good in zip(rounds, ok):
        yield r, s, (next(results) if good else "a line the replay cannot read")


def bc_rows(result: dict, *, skip_forced_play: bool) -> Iterator[tuple[str, int, np.ndarray, int, np.ndarray]]:
    """The rows `ParquetBCDataset` keeps from one replayed Round, in order:
    (decision_type, seat, features, target, legal mask)."""
    from tichu_training.bc.heads import HEAD_LOGIT_DIMS

    for i, kind in enumerate(result["kind"].tolist()):
        decision_type = DECISION_TYPES.get(kind)
        target = int(result["target"][i])
        if decision_type is None or target < 0:
            continue
        if decision_type == "play":
            mask = result["mask"][i]
            if skip_forced_play and int(mask.sum()) == 1:
                continue
            if not mask[target]:
                continue
        else:
            mask = np.ones(HEAD_LOGIT_DIMS[decision_type], dtype=bool)
        yield decision_type, int(result["seat"][i]), result["features"][i], target, mask


def bc_examples(game: ParsedGame, valid_rounds, *, skip_forced_play: bool, skill_lookup: dict,
                neutral_decile: int, sample_weight: float):
    """The `BCExample`s of one game, as `ParquetBCDataset` builds them, from the
    Rust replay."""
    from tichu_training.bc.dataset import BCExample
    from tichu_training.bsw.records import game_team_totals

    team_totals = game_team_totals(game)
    for parsed_round, _start, result in replay_game_rust(game, only_rounds=valid_rounds):
        if not isinstance(result, dict):
            continue
        outcome = float(parsed_round.ergebnis[0] - parsed_round.ergebnis[1])
        for decision_type, seat, features, target, mask in bc_rows(
                result, skip_forced_play=skip_forced_play):
            team = seat % 2
            yield BCExample(
                decision_type=decision_type,
                features=features,
                target=target,
                legal_mask=mask,
                sample_weight=sample_weight,
                skill_decile=skill_lookup.get(parsed_round.handles[seat], neutral_decile),
                round_outcome=outcome,
                game_won=None if team_totals is None else team_totals[team] > team_totals[1 - team],
            )

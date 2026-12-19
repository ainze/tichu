"""Structured records produced by parsing one .tch file.

`ParsedAction` represents one decision recorded in the log — a play, pass,
schupfen submission, Mahjong-wish declaration, Dragon-give, or Tichu/Grand-
Tichu call. `ParsedRound` collects all decisions of one round plus the dealt
hands and the recorded `Ergebnis`. `ParsedGame` is the full multi-round game.

These records are deliberately closer to the BSW log than to the engine: a
later replay step converts them into engine actions and verifies legality and
score consistency.
"""

import random
from dataclasses import dataclass, field
from typing import Iterator

from tichu_training.cards.combinations import CardOrSpecial


@dataclass(frozen=True)
class ParsedAction:
    player: int
    kind: str  # 'play' | 'pass' | 'wish' | 'dragon_give' | 'tichu' | 'grand_tichu' | 'schupfen'
    cards: tuple[CardOrSpecial, ...] = ()
    wish_rank: int | None = None
    dragon_target: int | None = None
    schupfen_to_next: CardOrSpecial | None = None
    schupfen_to_partner: CardOrSpecial | None = None
    schupfen_to_previous: CardOrSpecial | None = None


@dataclass(frozen=True)
class ParsedRound:
    round_index: int
    pre_deal_hands: tuple[frozenset[CardOrSpecial], ...]  # 8 cards each
    start_hands: tuple[frozenset[CardOrSpecial], ...]     # 14 cards each
    grand_tichu_callers: frozenset[int]
    tichu_callers: frozenset[int]
    schupfen: tuple[ParsedAction, ...]
    plays: tuple[ParsedAction, ...]
    ergebnis: tuple[int, int]  # team 0 score, team 1 score for this round
    # Per-round handles — seat-stable within a round but may change between
    # rounds (BSW player substitution) or be empty ("") for an Anonymous Seat.
    # Downstream attribution (parquet `player_handle`, TrueSkill sweep) reads
    # from here, never from any game-level snapshot. See ADR-0010.
    handles: tuple[str, str, str, str] = ("", "", "", "")
    # Seats with a `Tichu:` line in the round HEADER (before `Schupfen:`), as
    # logged. Includes the round starter, whose post-exchange call BSW also
    # writes there; see `bc.schupfen_training.pre_schupfen_tichu_callers` (#105).
    # Not derivable from `plays`: a call at the top of `Rundenverlauf` also
    # precedes the first play.
    header_tichu_callers: frozenset[int] = frozenset()


@dataclass(frozen=True)
class ParsedGame:
    # Handles are intentionally NOT stored at game-level — they're per-round
    # to capture BSW mid-game player substitution and anonymous seats. Read
    # `parsed_round.handles[seat]` for the canonical identity at a given
    # moment. See ADR-0010.
    game_id: str | None
    rounds: tuple[ParsedRound, ...]


# Tichu Game-to-1000 threshold. A `ParsedGame` is a Complete Game when at
# least one team's cumulative ergebnis reaches this value; otherwise the
# log represents an Incomplete Session (abandoned mid-game). See GLOSSARY.md.
_COMPLETE_GAME_THRESHOLD: int = 1000


def game_team_totals(game: ParsedGame) -> tuple[int, int] | None:
    """Sum per-round `ergebnis` across the game.

    Returns `(team0_total, team1_total)` for a **Complete Game** (at least
    one team's total ≥ 1000), or `None` for an **Incomplete Session**.
    Callers use the None case to stamp `game_won` as NULL and exclude the
    row from AWR's game-outcome value target.
    """
    t0 = sum(r.ergebnis[0] for r in game.rounds)
    t1 = sum(r.ergebnis[1] for r in game.rounds)
    if t0 < _COMPLETE_GAME_THRESHOLD and t1 < _COMPLETE_GAME_THRESHOLD:
        return None
    return (t0, t1)


def round_start_scores(game: ParsedGame) -> tuple[tuple[int, int], ...]:
    """The game score `(team0, team1)` at the START of each round of `game`.

    Parallel to `game.rounds`: entry i is the sum of rounds 0..i-1's
    `ergebnis` (round 0 starts at 0-0). Works for Incomplete Sessions too —
    the running total never needs the game to finish. This is the score a
    v8 net sees in `team_scores` for every decision of that round (#104).
    """
    out: list[tuple[int, int]] = []
    t0 = t1 = 0
    for r in game.rounds:
        out.append((t0, t1))
        t0 += r.ergebnis[0]
        t1 += r.ergebnis[1]
    return tuple(out)


def rounds_with_start_scores(
    game: ParsedGame,
) -> Iterator[tuple[ParsedRound, tuple[int, int]]]:
    """Each round of `game` with the game score at its start (`round_start_scores`).

    The one pairing every per-round consumer (BC rows, call / schupfen rows, the
    eval replays) uses, so none of them replays a round from 0-0 by accident."""
    return zip(game.rounds, round_start_scores(game))


def grand_caller_order(parsed_round: ParsedRound) -> tuple[int, ...]:
    """The round's Grand Tichu callers in log-line order (the order of the
    `Grosses Tichu` lines, kept by the parser as `ParsedAction(kind=
    "grand_tichu")` entries in `plays`), de-duplicated keeping the first
    occurrence (BSW logs occasionally repeat a seat). Any caller in the
    `grand_tichu_callers` set without a line is appended in seat order."""
    order: list[int] = []
    for action in parsed_round.plays:
        if action.kind == "grand_tichu" and action.player not in order:
            order.append(action.player)
    order.extend(s for s in sorted(parsed_round.grand_tichu_callers) if s not in order)
    return tuple(order)


def visible_grand_callers(
    order: tuple[int, ...], seat: int, *, game_id: str, round_index: int,
) -> frozenset[int]:
    """The Grand Tichu callers `seat` sees at its own Grand Tichu decision
    (#103), given the round's de-duplicated caller `order`.

    * A **caller** sees the callers listed before its own line.
    * A **non-caller** has no line, so its decision time is unknown. It is
      placed at a uniformly random slot among the k+1 positions of the k-caller
      order and sees the callers before that slot. The slot is seeded from
      (game_id, round_index, seat), so rows are reproducible.

    Why not "a non-caller sees ALL callers": it makes what a row sees depend on
    its label. Non-callers would always see every caller, callers only the
    earlier ones, so a visible caller would predict "decline" even when no seat
    reacts to anyone. In a seeded null simulation (independent calls at p=0.08,
    random log order) that rule gave P(call | opponent call visible) = 0.042 vs
    0.087 otherwise, a fabricated opponent-call effect. The random slot gives
    0.080 vs 0.080. Under a real effect the random slot can only attenuate it
    (some non-callers are shown fewer callers than they actually saw); it never
    invents one."""
    if seat in order:
        return frozenset(order[:order.index(seat)])
    rng = random.Random(f"grand-slot:{game_id}:{round_index}:{seat}")
    return frozenset(order[:rng.randint(0, len(order))])


def pre_schupfen_tichu_callers(parsed_round: ParsedRound) -> frozenset[int]:
    """Seats certainly known to have called Tichu BEFORE the exchange (#105).

    BSW logs a header `Tichu:` line (before `Schupfen:`) for real pre-schupfen
    calls AND for the round starter's call, which is made after the exchange,
    just before leading (15% of starter-rounds vs 0.34% for the other seats).
    The two cannot be told apart for the starter, so the starter is dropped.
    The starter is the first seat to play or pass in `Rundenverlauf`.
    """
    starter = next(
        (a.player for a in parsed_round.plays if a.kind in ("play", "pass")),
        None,
    )
    return frozenset(s for s in parsed_round.header_tichu_callers if s != starter)

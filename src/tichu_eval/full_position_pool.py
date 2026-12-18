"""Full-strength Starting-Position Pool.

A Full-strength Starting Position is the pre-Schupfen deal (the four 14-card
hands) plus each seat's Grand-Tichu Prefix — the
first 8 cards in deal order. The prefix is a genuine subset of the 14 cards that
seat then Schupfens and Plays in the same Round; only the 8/6 split point is
fixed by convention (deck-deal order). See ADR-0025.

The Pool's identity is exactly `(seed, n)`: same inputs produce identical
positions and identical serialized files.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from tichu_training.cards.deck import fresh_deck

NUM_PLAYERS = 4
INITIAL_HAND_SIZE = 14
_GRAND_PREFIX_SIZE = 8

_DECK = fresh_deck()
_CARD_TO_ID: dict = {card: i for i, card in enumerate(_DECK)}
_ID_TO_CARD: tuple = tuple(_DECK)


@dataclass(frozen=True)
class FullStartingPosition:
    """The four 14-card hands at the Schupfen Decision, each seat's Grand-Tichu
    Prefix (its first 8 cards in deal order) and the Game score the Round starts
    from (0-0 for every generated or loaded Pool)."""

    hands: tuple[frozenset, ...]
    grand_prefixes: tuple[frozenset, ...]
    scores: tuple[int, int] = (0, 0)


def _ordered_hands(seed: int) -> list[list]:
    """The deal of `seed` in deal order: a seeded shuffle of the fresh deck, 14
    cards a seat. The same stream the Python engine's `deal_for_schupfen` used, so
    old seeds and Pools mean the same deals."""
    rng = random.Random(seed)
    deck = list(fresh_deck())
    rng.shuffle(deck)
    return [
        deck[p * INITIAL_HAND_SIZE : (p + 1) * INITIAL_HAND_SIZE]
        for p in range(NUM_PLAYERS)
    ]


def generate_full_position_pool(seed: int, n: int) -> list[FullStartingPosition]:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    pool: list[FullStartingPosition] = []
    for i in range(n):
        ordered = _ordered_hands(seed + i)
        pool.append(FullStartingPosition(
            hands=tuple(frozenset(hand) for hand in ordered),
            grand_prefixes=tuple(frozenset(hand[:_GRAND_PREFIX_SIZE]) for hand in ordered),
        ))
    return pool


def save_full_position_pool(
    pool: Sequence[FullStartingPosition], path: Path
) -> None:
    """Persist each position's 14-card hands and 8-card Grand-Tichu Prefixes as
    card-id lists. Order within a list is irrelevant — the prefix is stored
    explicitly, so the 8/6 split survives without preserving deal order on disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict = {"deal_index": pa.array(list(range(len(pool))), type=pa.int32())}
    for p in range(NUM_PLAYERS):
        columns[f"hand_p{p}"] = pa.array(
            [sorted(_CARD_TO_ID[c] for c in pos.hands[p]) for pos in pool],
            type=pa.list_(pa.int8()),
        )
        columns[f"prefix_p{p}"] = pa.array(
            [sorted(_CARD_TO_ID[c] for c in pos.grand_prefixes[p]) for pos in pool],
            type=pa.list_(pa.int8()),
        )
    pq.write_table(pa.table(columns), path)


def load_full_position_pool(path: Path) -> list[FullStartingPosition]:
    table = pq.read_table(Path(path))
    hands_by_player = [table.column(f"hand_p{p}").to_pylist() for p in range(NUM_PLAYERS)]
    prefixes_by_player = [
        table.column(f"prefix_p{p}").to_pylist() for p in range(NUM_PLAYERS)
    ]
    pool: list[FullStartingPosition] = []
    for row in range(table.num_rows):
        hands = tuple(
            frozenset(_ID_TO_CARD[i] for i in hands_by_player[p][row])
            for p in range(NUM_PLAYERS)
        )
        prefixes = tuple(
            frozenset(_ID_TO_CARD[i] for i in prefixes_by_player[p][row])
            for p in range(NUM_PLAYERS)
        )
        pool.append(FullStartingPosition(hands=hands, grand_prefixes=prefixes))
    return pool

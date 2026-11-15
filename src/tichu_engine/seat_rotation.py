"""Seat rotation: move the whole table round by `k` seats.

Tichu has no special seat. Moving every player `k` places round the table
(seat `i` becomes seat `(i + k) % 4`) gives a game that plays out identically,
so an agent should choose the same action either way. The v8 featurizer
(ADR-0046) is exactly invariant to this: `featurize(rotate_private(pv, k)) ==
featurize(pv)`, pinned in `tests/training/featurizer/test_featurize_v8.py`.
Featurizers up to v7 encode some sections by absolute seat, so nets trained on
them are only approximately invariant.

Every per-seat field of the state is rotated here. `PER_SEAT_*` and `SEAT_FREE_*`
list the fields explicitly so the tests fail when a field is added and nobody
decided whether it carries a seat.
"""

from __future__ import annotations

from dataclasses import fields, replace

from tichu_engine.legality import BombInterrupt, DragonGive
from tichu_engine.rich_history import RichHistory
from tichu_engine.state import (
    DragonGivePending,
    GameState,
    MahjongWishPending,
    Play,
    PrivateState,
    PublicState,
    SchupfenPending,
    Trick,
)

NUM_PLAYERS = 4

# PublicState fields that are 4-tuples indexed by absolute seat.
PER_SEAT_PUBLIC = (
    "hand_sizes",
    "round_points_by_player",
    "played_cards_by_player",
    "declined_top_by_player",
    "lead_summary_by_player",
    "pass_stats_by_player",
)
# PublicState fields that hold seat numbers (or seat-indexed objects), handled
# one by one in `rotate_public`.
SEAT_VALUED_PUBLIC = (
    "current_player",
    "scores",  # indexed by team, which flips when k is odd
    "trick",
    "pending_decision",
    "out_order",
    "tichu_callers",
    "grand_tichu_callers",
    "rich_history",
)
SEAT_FREE_PUBLIC = ("mahjong_wish", "played_cards_this_round")

PER_SEAT_RICH = (
    "declined_ctx",
    "wish_void",
    "declined_bomb",
    "declined_counts",
    "declined_lengths",
    "declined_stake",
    "lead_high_single",
    "wish_soft",
)
# card_play_order is indexed by card slot and holds play ordinals, not seats.
SEAT_FREE_RICH = ("card_play_order", "plays_so_far")


def _seat(i: int, k: int) -> int:
    return (i + k) % NUM_PLAYERS


def _perm(arr: tuple, k: int) -> tuple:
    """Rotate a seat-indexed 4-tuple: the entry for seat i moves to seat i+k."""
    return tuple(arr[(j - k) % NUM_PLAYERS] for j in range(NUM_PLAYERS))


def _seats(s, k: int) -> frozenset:
    return frozenset(_seat(i, k) for i in s)


def rotate_trick(trick: Trick, k: int) -> Trick:
    return replace(
        trick,
        plays=tuple(Play(player=_seat(p.player, k), combination=p.combination)
                    for p in trick.plays),
        leader=None if trick.leader is None else _seat(trick.leader, k),
        passes=_seats(trick.passes, k),
    )


def rotate_pending(pending, k: int):
    if pending is None:
        return None
    if isinstance(pending, DragonGivePending):
        return replace(pending, winner=_seat(pending.winner, k))
    if isinstance(pending, MahjongWishPending):
        return replace(pending, player=_seat(pending.player, k))
    if isinstance(pending, SchupfenPending):
        # Entries are (to_next, to_partner, to_previous): relative, so only the
        # seat index moves.
        return replace(pending, submitted=_perm(pending.submitted, k))
    raise TypeError(f"unknown pending decision: {type(pending).__name__}")


def rotate_rich_history(rh: RichHistory, k: int) -> RichHistory:
    return replace(rh, **{f: _perm(getattr(rh, f), k) for f in PER_SEAT_RICH})


def rotate_public(pub: PublicState, k: int) -> PublicState:
    k %= NUM_PLAYERS
    if k == 0:
        return pub
    return replace(
        pub,
        **{f: _perm(getattr(pub, f), k) for f in PER_SEAT_PUBLIC},
        current_player=_seat(pub.current_player, k),
        scores=pub.scores if k % 2 == 0 else (pub.scores[1], pub.scores[0]),
        trick=rotate_trick(pub.trick, k),
        pending_decision=rotate_pending(pub.pending_decision, k),
        out_order=tuple(_seat(i, k) for i in pub.out_order),
        tichu_callers=_seats(pub.tichu_callers, k),
        grand_tichu_callers=_seats(pub.grand_tichu_callers, k),
        rich_history=rotate_rich_history(pub.rich_history, k),
    )


def rotate_private(pv: PrivateState, k: int) -> PrivateState:
    """The same decision with the table turned `k` seats; the player moves too.
    `schupfen_received` is by relative direction, so it is unchanged."""
    k %= NUM_PLAYERS
    if k == 0:
        return pv
    return replace(pv, player=_seat(pv.player, k), public=rotate_public(pv.public, k))


def rotate_game(state: GameState, k: int) -> GameState:
    k %= NUM_PLAYERS
    if k == 0:
        return state
    return replace(
        state,
        hands=_perm(state.hands, k),
        public=rotate_public(state.public, k),
        schupfen_received=_perm(state.schupfen_received, k),
    )


def rotate_action(action, k: int):
    """Rotate the seats an action names. Combinations, passes, wishes and card
    passes are seat-free (SchupfenPass is by relative direction)."""
    k %= NUM_PLAYERS
    if isinstance(action, DragonGive):
        return DragonGive(_seat(action.target, k))
    if isinstance(action, BombInterrupt):
        return replace(action, player=_seat(action.player, k))
    return action


def _check_field_lists() -> None:
    pub = {f.name for f in fields(PublicState)}
    listed = set(PER_SEAT_PUBLIC) | set(SEAT_VALUED_PUBLIC) | set(SEAT_FREE_PUBLIC)
    if pub != listed:
        raise AssertionError(f"PublicState fields not classified: {sorted(pub ^ listed)}")
    rich = {f.name for f in fields(RichHistory)}
    listed = set(PER_SEAT_RICH) | set(SEAT_FREE_RICH)
    if rich != listed:
        raise AssertionError(f"RichHistory fields not classified: {sorted(rich ^ listed)}")

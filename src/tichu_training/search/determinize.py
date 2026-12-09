"""Determinization Sampler (ADR-0030).

Turns an Observation — an acting Player's ``PrivateState`` plus the Belief
Model's ``(3, 56)`` per-card occupancy marginals (relative-seat order:
next / partner / previous) — into a Determinized World: a perfect-information
``GameState`` whose three opponent Hands are a constraint-respecting,
belief-weighted assignment of the unseen cards.

Torch-free: the Belief Model forward happens upstream; this module consumes the
already-computed marginals as a plain array, so it imports cheaply and tests
deterministically.
"""

import random

import numpy as np

from tichu_engine.deck import fresh_deck
from tichu_engine.state import GameState, PrivateState
from tichu_training.card_slots import card_slot


def sample_determinized_world(
    own_view: PrivateState,
    belief: np.ndarray | None,
    rng: random.Random,
) -> GameState:
    """Sample one Determinized World from an Observation.

    ``belief`` is a ``(3, 56)`` array of per-card occupancy probabilities in
    relative-seat order (next / partner / previous); ``None`` selects the
    belief-off ablation (uniform over feasible opponents).
    """
    root = own_view.player
    seen = set(own_view.hand) | set(own_view.public.played_cards_this_round)
    unseen = [c for c in fresh_deck() if c not in seen]
    opp_seats = [(root + 1) % 4, (root + 2) % 4, (root + 3) % 4]

    capacity = {s: own_view.public.hand_sizes[s] for s in opp_seats}
    if sum(capacity.values()) != len(unseen):
        raise ValueError(
            f"opponent capacities {capacity} sum to {sum(capacity.values())}, "
            f"but {len(unseen)} cards are unseen — inconsistent Observation"
        )
    buckets: dict[int, set] = {s: set() for s in opp_seats}
    for card in unseen:
        eligible = [s for s in opp_seats if capacity[s] > 0]
        seat = _draw_holder(card, eligible, opp_seats, belief, rng)
        buckets[seat].add(card)
        capacity[seat] -= 1

    hands = tuple(
        own_view.hand if s == root else frozenset(buckets[s])
        for s in range(4)
    )
    return GameState(hands=hands, public=own_view.public)


_MAX_REJECTIONS = 2000


def sample_uniform_world(own_view: PrivateState, rng: random.Random,
                         pins: dict | None = None) -> GameState:
    """Sample a Determinized World as a fair deal of the unseen cards.

    Unlike `sample_determinized_world(..., belief=None)`, which walks the deck in
    a fixed order and is biased against short hands (see the 2026-12-08 handoff
    note), every assignment consistent with the hard facts is equally likely:

    * cards the root passed stay with their recipient until played;
    * a proven wish void (`rich_history.is_wish_void`) keeps that rank's natural
      cards away from the seat;
    * the rest is shuffled and sliced by remaining hand size (rejection-sampled
      against the voids, which is exact; a capacity-weighted fallback covers
      the rare case where rejection keeps failing).

    `pins` maps unseen cards to the opponent seat that must hold them (the
    partial oracle's revealed holders); cards the root can see are ignored.

    The world also carries the exchange facts the root knows (its own received
    cards, and its gifts in the recipients' received slots), so rollout seats
    featurize them as they would in the real deal.
    """
    root = own_view.player
    public = own_view.public
    played = public.played_cards_this_round
    seen = set(own_view.hand) | set(played)
    opp_seats = [(root + 1) % 4, (root + 2) % 4, (root + 3) % 4]

    pinned: dict[int, set] = {s: set() for s in opp_seats}
    for offset, card in zip((1, 2, 3), own_view.schupfen_given):
        if card is not None and card not in played:
            pinned[(root + offset) % 4].add(card)
    for card, seat in (pins or {}).items():
        if card not in seen and seat in pinned:
            for s in opp_seats:
                pinned[s].discard(card)
            pinned[seat].add(card)
    free = [c for c in fresh_deck()
            if c not in seen and not any(c in p for p in pinned.values())]
    capacity = {s: public.hand_sizes[s] - len(pinned[s]) for s in opp_seats}
    if sum(capacity.values()) != len(free) or min(capacity.values()) < 0:
        raise ValueError(
            f"opponent capacities {capacity} do not fit {len(free)} free unseen "
            "cards — inconsistent Observation")

    history = public.rich_history

    def forbidden(card, seat) -> bool:
        rank = getattr(card, "rank", None)
        return (isinstance(rank, int) and 2 <= rank <= 14
                and history.is_wish_void(seat, rank))

    constrained = any(forbidden(c, s) for c in free for s in opp_seats)
    buckets = None
    for _ in range(_MAX_REJECTIONS if constrained else 1):
        deal = free[:]
        rng.shuffle(deal)
        cut, trial = 0, {}
        for s in opp_seats:
            trial[s] = set(deal[cut:cut + capacity[s]])
            cut += capacity[s]
        if not constrained or not any(
                forbidden(c, s) for s in opp_seats for c in trial[s]):
            buckets = trial
            break
    if buckets is None:
        buckets = _capacity_weighted_deal(free, capacity, opp_seats, forbidden, rng)

    hands = tuple(
        own_view.hand if s == root else frozenset(buckets[s] | pinned[s])
        for s in range(4))
    return GameState(hands=hands, public=public,
                     schupfen_received=_known_exchange(own_view))


def _capacity_weighted_deal(free, capacity, opp_seats, forbidden, rng):
    """Fallback when rejection keeps failing: place the most constrained cards
    first, each on an allowed seat weighted by its remaining capacity."""
    cap = dict(capacity)
    buckets: dict[int, set] = {s: set() for s in opp_seats}
    order = sorted(free, key=lambda c: -sum(forbidden(c, s) for s in opp_seats))
    for card in order:
        allowed = [s for s in opp_seats if cap[s] > 0 and not forbidden(card, s)]
        if not allowed:
            allowed = [s for s in opp_seats if cap[s] > 0]
        seat = rng.choices(allowed, weights=[cap[s] for s in allowed], k=1)[0]
        buckets[seat].add(card)
        cap[seat] -= 1
    return buckets


def _known_exchange(own_view: PrivateState) -> tuple:
    """`GameState.schupfen_received` with what the root knows filled in: its own
    received cards, and each card it passed in the recipient's slot (to_next
    lands as the next seat's from_previous = index 2, to_partner as the
    partner's from_partner = 1, to_previous as the previous seat's from_next =
    0). Everything else stays unknown (None)."""
    root = own_view.player
    if all(c is None for c in own_view.schupfen_received) and all(
            c is None for c in own_view.schupfen_given):
        return (None, None, None, None)
    received: list = [None] * 4
    received[root] = tuple(own_view.schupfen_received)
    for offset, slot, card in zip((1, 2, 3), (2, 1, 0), own_view.schupfen_given):
        seat = (root + offset) % 4
        row = [None, None, None]
        if received[seat] is not None:
            row = list(received[seat])
        row[slot] = card
        received[seat] = tuple(row)
    return tuple(received)


def _draw_holder(card, eligible, opp_seats, belief, rng):
    """Pick one capacity-eligible opponent seat for ``card``, weighted by the
    Belief marginals. Falls back to uniform when belief is absent or assigns the
    card zero mass across every eligible opponent."""
    if belief is None:
        return rng.choice(eligible)
    slot = card_slot(card)
    weights = [float(belief[opp_seats.index(s), slot]) for s in eligible]
    if sum(weights) <= 0.0:
        return rng.choice(eligible)
    return rng.choices(eligible, weights=weights, k=1)[0]

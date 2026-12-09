"""Uniform Determinization Sampler: a fair deal of the unseen cards.

The legacy sampler walks the deck in a fixed order and drops each card on a
uniformly chosen seat with room, so short hands fill up with early (low Jade)
cards and almost never get a special. These tests pin the replacement's
contract: every opponent's share of any card equals its share of the free
capacity, and the hard facts the root knows are respected — cards it passed
stay with their recipient until played, and a proven wish void is honoured.
"""

import random

import pytest

from tichu_engine.cards import DRAGON, Card
from tichu_engine.deck import fresh_deck
from tichu_engine.rich_history import RichHistory
from tichu_engine.state import PrivateState, PublicState, Trick
from tichu_training.search.determinize import sample_uniform_world


def _view(caps, *, given=(None, None, None), received=(None, None, None),
          rich_history=None, own_first=True):
    """Root = seat 0 with 14 cards; opponents hold `caps`; the rest are played.
    The Dragon is always unseen (the last deck card is never own or played)."""
    deck = list(fresh_deck())
    n_unseen = sum(caps)
    own = frozenset(deck[:14])
    unseen = deck[-n_unseen:]
    played = frozenset(c for c in deck[14:] if c not in unseen)
    kw = {} if rich_history is None else {"rich_history": rich_history}
    public = PublicState(
        current_player=0, hand_sizes=(14, *caps), scores=(0, 0),
        trick=Trick.empty(), played_cards_this_round=played, **kw)
    return PrivateState(player=0, hand=own, public=public,
                        schupfen_received=received, schupfen_given=given), unseen


def test_uniform_world_is_a_valid_partition():
    view, unseen = _view((5, 10, 12))
    world = sample_uniform_world(view, random.Random(0))
    assert world.hands[0] == view.hand
    assert [len(world.hands[s]) for s in (1, 2, 3)] == [5, 10, 12]
    assert world.hands[1] | world.hands[2] | world.hands[3] == set(unseen)


@pytest.mark.parametrize("caps", [(5, 10, 12), (3, 8, 11), (1, 9, 11)])
def test_dragon_holder_frequency_matches_capacity_share(caps):
    # The legacy sampler gives the Dragon to a 5-card opponent 1.8% of the time
    # at (5, 10, 12); a fair deal gives it 5/27 = 18.5%.
    view, _ = _view(caps)
    n = 6000
    counts = [0, 0, 0]
    rng = random.Random(1)
    for _ in range(n):
        world = sample_uniform_world(view, rng)
        for i, s in enumerate((1, 2, 3)):
            counts[i] += DRAGON in world.hands[s]
    total = sum(caps)
    for i, cap in enumerate(caps):
        expected = cap / total
        sd = (expected * (1 - expected) / n) ** 0.5
        assert abs(counts[i] / n - expected) < 5 * sd + 1e-3


def test_passed_cards_stay_with_their_recipient_until_played():
    _, unseen = _view((14, 14, 14))
    # Root passed three unseen cards: to_next (seat 1), to_partner (2), to_previous (3).
    given = (unseen[0], unseen[1], unseen[2])
    view, _ = _view((14, 14, 14), given=given)
    for seed in range(50):
        world = sample_uniform_world(view, random.Random(seed))
        assert given[0] in world.hands[1]
        assert given[1] in world.hands[2]
        assert given[2] in world.hands[3]


def test_a_played_passed_card_is_not_pinned():
    # A passed card that was already played is simply not in any hand.
    view, unseen = _view((5, 10, 12))
    played_given = next(iter(view.public.played_cards_this_round))
    view, _ = _view((5, 10, 12), given=(played_given, None, None))
    world = sample_uniform_world(view, random.Random(0))
    assert all(played_given not in world.hands[s] for s in (1, 2, 3))


def test_proven_wish_void_is_honoured():
    view, unseen = _view((5, 10, 12))
    rank = next(c.rank for c in unseen if isinstance(c, Card))
    history = RichHistory().with_proven_void(2, rank)
    view, _ = _view((5, 10, 12), rich_history=history)
    for seed in range(200):
        world = sample_uniform_world(view, random.Random(seed))
        assert not any(isinstance(c, Card) and c.rank == rank for c in world.hands[2])


def test_world_carries_what_the_root_knows_about_the_exchange():
    # Rollout seats must see the schupfen facts the root knows: its own
    # received cards, and its gifts in the recipients' received slots.
    view, unseen = _view((14, 14, 14), given=(None, None, None))
    given = (unseen[0], unseen[1], unseen[2])
    received = tuple(view.hand)[:3]
    view, _ = _view((14, 14, 14), given=given, received=received)
    world = sample_uniform_world(view, random.Random(0))
    assert world.private_view(0).schupfen_received == received
    assert world.private_view(0).schupfen_given == given


def test_same_seed_same_world():
    view, _ = _view((5, 10, 12))
    a = sample_uniform_world(view, random.Random(7))
    b = sample_uniform_world(view, random.Random(7))
    assert a.hands == b.hands


def test_hard_facts_map_to_the_right_seats_for_a_non_zero_root():
    # Root = seat 2: to_next is seat 3, to_partner seat 0, to_previous seat 1.
    deck = list(fresh_deck())
    own = frozenset(deck[:14])
    unseen = deck[14:]
    rank = next(c.rank for c in unseen if isinstance(c, Card))
    history = RichHistory().with_proven_void(1, rank)
    given = (unseen[-1], unseen[-2], unseen[-3])
    public = PublicState(current_player=2, hand_sizes=(14, 14, 14, 14), scores=(0, 0),
                         trick=Trick.empty(), rich_history=history)
    view = PrivateState(player=2, hand=own, public=public, schupfen_given=given)
    for seed in range(100):
        world = sample_uniform_world(view, random.Random(seed))
        assert world.hands[2] == own
        assert given[0] in world.hands[3]
        assert given[1] in world.hands[0]
        assert given[2] in world.hands[1]
        assert not any(isinstance(c, Card) and c.rank == rank for c in world.hands[1])
    assert world.private_view(2).schupfen_given == given


def test_extra_pins_place_revealed_cards_with_their_true_holder():
    # The partial oracle reveals a few true holders; the rest stays a fair deal.
    from tichu_engine.cards import PHOENIX

    view, unseen = _view((5, 10, 12))
    assert DRAGON in unseen and PHOENIX in unseen
    pins = {DRAGON: 1, PHOENIX: 3}
    for seed in range(100):
        world = sample_uniform_world(view, random.Random(seed), pins=pins)
        assert DRAGON in world.hands[1] and PHOENIX in world.hands[3]
        assert [len(world.hands[s]) for s in (1, 2, 3)] == [5, 10, 12]

"""Public card↔slot mapping (Q2 of the schupfen design pass).

The Schupfen Network outputs 56-way logits per direction; it needs the
inverse `slot_to_card` to decode predicted slots back to a `SchupfenPass`.
The Rust featurizer encodes hands into the same 56-slot layout — these tests
pin that a card's slot is the Own Hand column Rust lights for it (no second
table to drift).
"""

import pytest

from tichu_training.cards import Card, DOG, DRAGON, MAHJONG, PHOENIX, Suit
from tichu_training import card_slots
from tichu_training.featurizer import SECTION_OFFSETS


_ALL_NATURALS = [Card(s, r) for s in Suit for r in range(2, 15)]
_ALL_SPECIALS = [MAHJONG, DOG, PHOENIX, DRAGON]
_ALL_CARDS = _ALL_NATURALS + _ALL_SPECIALS


def test_card_slots_constant_is_56():
    assert card_slots.CARD_SLOTS == 56


def test_card_slot_round_trips_for_every_card():
    for c in _ALL_CARDS:
        slot = card_slots.card_slot(c)
        assert 0 <= slot < 56
        assert card_slots.slot_to_card(slot) == c


def test_card_slot_matches_the_rust_featurizer_ordering():
    """A card's slot MUST be its Own Hand column in the Rust Feature Vector.
    Drift here would silently mis-train every checkpoint."""
    import tichu_rust
    try:
        rs = tichu_rust.load()
    except ImportError as e:
        pytest.skip(f"tichu_rs unavailable: {e}")
    off = SECTION_OFFSETS["own_hand"]
    for k in range(4):
        hands = [_ALL_CARDS[14 * ((k + s) % 4):14 * ((k + s) % 4) + 14] for s in range(4)]
        r = rs.Round([sum(1 << card_slots.card_slot(c) for c in h) for h in hands])
        own = r.features(0)[off:off + 56]
        assert sorted(int(i) for i in own.nonzero()[0]) == sorted(card_slots.card_slot(c) for c in hands[0])


def test_slots_cover_full_range_without_collision():
    seen = {card_slots.card_slot(c) for c in _ALL_CARDS}
    assert len(seen) == 56
    assert seen == set(range(56))

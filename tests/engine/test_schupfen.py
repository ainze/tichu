"""Schupfen: the pre-play 3-card pass.

Each player passes one card to each of the three other players. Once all four
submissions are in, the engine applies the exchange and sets the current player
to the Mahjong holder for the first trick.
"""

import pytest

from tichu_engine.cards import Card, MAHJONG, Suit
from tichu_engine.engine import step
from tichu_engine.legality import SchupfenPass, legal_actions
from tichu_engine.state import (
    SchupfenPending,
    deal_for_schupfen,
)

from tichu_inference.codec import card_to_id


def _c(suit: Suit, rank: int) -> Card:
    return Card(suit=suit, rank=rank)


# ---- Initial state ----

def test_deal_for_schupfen_starts_with_pending_decision():
    state = deal_for_schupfen(seed=0)
    assert isinstance(state.public.pending_decision, SchupfenPending)
    assert state.public.pending_decision.submitted == (None, None, None, None)
    assert state.public.current_player == 0
    assert state.public.hand_sizes == (14, 14, 14, 14)


def test_deal_for_schupfen_is_deterministic_with_seed():
    a = deal_for_schupfen(seed=42)
    b = deal_for_schupfen(seed=42)
    for player in range(4):
        assert a.hands[player] == b.hands[player]


# ---- Legal actions during schupfen ----

def test_legal_actions_during_schupfen_returns_three_card_permutations():
    state = deal_for_schupfen(seed=0)
    options = legal_actions(state)
    # 14 * 13 * 12 = 2184 valid orderings.
    assert len(options) == 14 * 13 * 12
    sample = next(iter(options))
    assert isinstance(sample, SchupfenPass)


# ---- Recording submissions ----

def test_schupfen_step_records_submission_and_advances_player():
    state = deal_for_schupfen(seed=0)
    hand0 = list(state.hands[0])
    action = SchupfenPass(to_next=hand0[0], to_partner=hand0[1], to_previous=hand0[2])
    next_state, _, _, _ = step(state, action)
    pending = next_state.public.pending_decision
    assert isinstance(pending, SchupfenPending)
    assert pending.submitted[0] == (hand0[0], hand0[1], hand0[2])
    assert pending.submitted[1] is None
    assert next_state.public.current_player == 1


# ---- Full exchange ----

def _submit_all_schupfens(state):
    """Helper: each player passes their first three cards (in iteration order)
    in (next, partner, previous) order."""
    for _ in range(4):
        current = state.public.current_player
        hand = list(state.hands[current])
        action = SchupfenPass(to_next=hand[0], to_partner=hand[1], to_previous=hand[2])
        state, _, _, _ = step(state, action)
    return state


def test_schupfen_after_all_submissions_clears_pending_and_sets_mahjong_leader():
    state = deal_for_schupfen(seed=0)
    state = _submit_all_schupfens(state)
    assert state.public.pending_decision is None
    mahjong_holder = next(p for p in range(4) if MAHJONG in state.hands[p])
    assert state.public.current_player == mahjong_holder


def test_schupfen_preserves_hand_sizes():
    state = deal_for_schupfen(seed=0)
    state = _submit_all_schupfens(state)
    assert state.public.hand_sizes == (14, 14, 14, 14)
    for p in range(4):
        assert len(state.hands[p]) == 14


def test_schupfen_exchanges_cards_between_players():
    state = deal_for_schupfen(seed=0)
    # Capture each player's chosen "to_next" card (will end up with player+1).
    sent_to_next = {}
    initial_hands = state.hands
    for _ in range(4):
        current = state.public.current_player
        hand = list(state.hands[current])
        sent_to_next[current] = hand[0]
        action = SchupfenPass(to_next=hand[0], to_partner=hand[1], to_previous=hand[2])
        state, _, _, _ = step(state, action)
    # After exchange, each player's hand contains the to_next card from their predecessor.
    for sender in range(4):
        recipient = (sender + 1) % 4
        assert sent_to_next[sender] in state.hands[recipient]
        assert sent_to_next[sender] not in state.hands[sender]


def test_private_view_exposes_schupfen_received_provenance():
    """v6 (ADR-0038): after the exchange, private_view(r).schupfen_received holds
    r's three received cards by relative give-direction [from_next, from_partner,
    from_previous]. Here every seat sends its hand[0] as `to_next`, so seat r's
    `from_previous` card is the to_next card sent by the previous seat (r-1)."""
    state = deal_for_schupfen(seed=0)
    sent_to_next: dict[int, object] = {}
    for _ in range(4):
        current = state.public.current_player
        hand = list(state.hands[current])
        sent_to_next[current] = hand[0]
        state, _, _, _ = step(
            state, SchupfenPass(to_next=hand[0], to_partner=hand[1], to_previous=hand[2])
        )
    for r in range(4):
        pv = state.private_view(r)
        assert pv.schupfen_received[2] == sent_to_next[(r - 1) % 4]  # from_previous
        # The received cards are exactly the three cards that arrived in r's hand.
        assert set(pv.schupfen_received).issubset(pv.hand)


def test_schupfen_received_persists_through_the_round():
    """The provenance is set once at the exchange and must survive every `step`
    reconstruction of GameState until the round ends. Guards against a step branch
    that rebuilds GameState without carrying schupfen_received forward."""
    state = deal_for_schupfen(seed=0)
    state = _submit_all_schupfens(state)
    expected = state.schupfen_received
    assert all(r is not None for r in expected)  # set by the exchange
    for _ in range(500):
        actions = list(legal_actions(state))
        if not actions:
            break
        state, _, done, _ = step(state, actions[0])
        if done:
            break
        assert state.schupfen_received == expected


def test_schupfen_total_cards_preserved():
    state = deal_for_schupfen(seed=0)
    initial_all = set()
    for p in range(4):
        initial_all |= state.hands[p]
    state = _submit_all_schupfens(state)
    final_all = set()
    for p in range(4):
        final_all |= state.hands[p]
    assert initial_all == final_all  # no cards added or lost


def test_schupfen_start_state_matches_what_the_engine_actually_produces():
    """Independent check on the shared round-start constructor (v7, ADR-0044).

    `schupfen_start_state` is used by BOTH `deal_for_schupfen` and the BC
    Schupfen emitter, which means a test comparing those two can only prove they
    AGREE — never that either is right. This pins the constructor against engine
    BEHAVIOUR instead: hand sizes follow the real hands, and `current_player`
    advances through the seats as each seat submits, which is precisely the fact
    the emitter's `acting_seat` pinning depends on (a3438f9, +4.03).
    """
    from tichu_engine.state import deal_for_schupfen, schupfen_start_state

    dealt = deal_for_schupfen(seed=3)
    built = schupfen_start_state(dealt.hands)
    assert built.public.hand_sizes == tuple(len(h) for h in dealt.hands)
    assert built.public.hand_sizes == (14, 14, 14, 14)

    state = dealt
    for expected_seat in range(4):
        assert state.public.current_player == expected_seat, (
            "the engine must advance current_player through the seats during "
            "Schupfen — the emitter pins acting_seat on exactly this"
        )
        hand = sorted(state.hands[expected_seat], key=card_to_id)
        state, _, _, _ = step(state, SchupfenPass(
            to_next=hand[0], to_partner=hand[1], to_previous=hand[2],
        ))


# ---- v8 (ADR-0046, #102): self-only schupfen_given ----

def _submit_distinct_schupfens(state):
    """Each seat passes hand[0..2] as (to_next, to_partner, to_previous); returns
    the final state and each seat's literal submission."""
    sent: dict[int, tuple] = {}
    for _ in range(4):
        current = state.public.current_player
        hand = sorted(state.hands[current], key=card_to_id)
        sent[current] = (hand[0], hand[1], hand[2])
        state, _, _, _ = step(
            state, SchupfenPass(to_next=hand[0], to_partner=hand[1], to_previous=hand[2])
        )
    return state, sent


def test_private_view_schupfen_given_is_none_before_the_exchange():
    state = deal_for_schupfen(seed=0)
    for _ in range(3):  # three of four seats submitted: exchange not yet resolved
        assert all(state.private_view(r).schupfen_given == (None, None, None) for r in range(4))
        current = state.public.current_player
        hand = list(state.hands[current])
        state, _, _, _ = step(
            state, SchupfenPass(to_next=hand[0], to_partner=hand[1], to_previous=hand[2])
        )
    assert all(state.private_view(r).schupfen_given == (None, None, None) for r in range(4))


def test_private_view_schupfen_given_matches_the_seats_own_submission():
    """After the exchange, seat r sees exactly the three cards it passed, ordered
    [to_next, to_partner, to_previous]."""
    state, sent = _submit_distinct_schupfens(deal_for_schupfen(seed=3))
    for r in range(4):
        assert state.private_view(r).schupfen_given == sent[r]


def test_schupfen_given_mirrors_the_receivers_schupfen_received():
    """given[to_X] of seat r is the card seat X reports receiving from r:
    next seat sees it as from_previous, partner as from_partner, previous seat
    as from_next."""
    state, _ = _submit_distinct_schupfens(deal_for_schupfen(seed=7))
    for r in range(4):
        given = state.private_view(r).schupfen_given
        assert given[0] == state.private_view((r + 1) % 4).schupfen_received[2]
        assert given[1] == state.private_view((r + 2) % 4).schupfen_received[1]
        assert given[2] == state.private_view((r + 3) % 4).schupfen_received[0]


def test_schupfen_given_persists_after_given_cards_are_played():
    """Given cards leave the giver's hand at the exchange and may later be played
    by the receiver; the giver's view must keep them for the whole round."""
    state, sent = _submit_distinct_schupfens(deal_for_schupfen(seed=0))
    given_cards = {c for cards in sent.values() for c in cards}
    played_a_given_card = False
    for _ in range(500):
        actions = list(legal_actions(state))
        if not actions:
            break
        state, _, done, _ = step(state, actions[-1])
        if done:
            break
        held = set().union(*state.hands)
        if given_cards - held:
            played_a_given_card = True
        for r in range(4):
            assert state.private_view(r).schupfen_given == sent[r]
    assert played_a_given_card

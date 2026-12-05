"""`step`'s legality check without re-enumerating legal_actions.

`step` validates every action against `legal_actions(state)`. On the co-train
rollout that re-check was the single largest engine cost: a Schupfen state
enumerates all 14*13*12 = 2184 permutations just to look one up, and a Play
state re-runs the beat filter its caller already ran. These tests pin that both
shortcuts accept and reject EXACTLY what the full enumeration does.
"""

import random

import pytest

from tichu_engine.deck import fresh_deck
from tichu_engine.engine import step
from tichu_engine.legality import Pass, SchupfenPass, legal_actions
from tichu_engine.state import deal_for_schupfen


def _first_play_state(seed: int):
    state = deal_for_schupfen(seed=seed)
    for _ in range(4):
        hand = list(state.hands[state.public.current_player])
        state, _, _, _ = step(state, SchupfenPass(hand[0], hand[1], hand[2]))
    assert state.public.pending_decision is None
    return state


# ---- Schupfen: validated directly, never enumerated ----

def test_schupfen_validation_matches_full_enumeration_on_random_triples():
    rng = random.Random(0)
    deck = list(fresh_deck())
    for seed in range(4):
        state = deal_for_schupfen(seed=seed)
        legal = legal_actions(state)
        hand = list(state.hands[state.public.current_player])
        candidates = [SchupfenPass(*rng.sample(hand, 3)) for _ in range(200)]
        # Off-hand cards and repeated cards — the two ways a pass can be illegal.
        candidates += [SchupfenPass(*rng.sample(deck, 3)) for _ in range(200)]
        candidates += [SchupfenPass(c, c, d) for c, d in zip(hand, reversed(hand))]
        candidates += [SchupfenPass(c, d, c) for c, d in zip(hand, reversed(hand))]
        for action in candidates:
            if action in legal:
                step(state, action)
            else:
                with pytest.raises(ValueError):
                    step(state, action)


def test_a_non_schupfen_action_is_rejected_while_schupfen_is_pending():
    with pytest.raises(ValueError):
        step(deal_for_schupfen(seed=0), Pass())


def test_a_schupfen_pass_is_rejected_outside_schupfen():
    state = _first_play_state(seed=0)
    hand = list(state.hands[state.public.current_player])
    with pytest.raises(ValueError):
        step(state, SchupfenPass(hand[0], hand[1], hand[2]))


# ---- Play: the caller's legal set is reused ----

def test_step_with_a_precomputed_legal_set_matches_step_without_it():
    state = _first_play_state(seed=1)
    for _ in range(60):
        legal = legal_actions(state)
        action = sorted(legal, key=repr)[0]
        a = step(state, action)
        b = step(state, action, legal=legal)
        assert a == b
        state, _, done, _ = a
        if done:
            break


def test_step_still_rejects_an_action_missing_from_the_given_legal_set():
    state = _first_play_state(seed=2)
    legal = legal_actions(state)
    action = next(iter(legal))
    with pytest.raises(ValueError):
        step(state, action, legal=legal - {action})

"""Record rounds played by the Python engine, for `trace_check` to replay in Rust.

    python rust/parity/trace.py <out.bin> --rounds 2000 --seed 0 [--export DIR]

Plays random legal moves, or the exported policy with --export. Each step stores
the action and checksums of what Python derived: the legal actions with their
action-space index and card cost, the Feature Vector, the play mask and the next
state. Half the random deals are barely shuffled, so bombs are common.
"""
import argparse
import random
import struct
import zlib
from collections import Counter

import numpy as np

from tichu_engine.bomb_windows import BombWindows
from tichu_engine.cards import PHOENIX, Card
from tichu_engine.card_slots import card_slot, slot_to_card
from tichu_engine.combinations import (
    FourOfAKindBomb, FullHouse, Pair, PairStep, Single, Straight, StraightFlushBomb, Triple)
from tichu_engine.engine import trick_point_value
from tichu_engine.legality import (
    BombInterrupt, DragonGive, MahjongWish, Pass, SchupfenPass, _cards_in, is_bomb_window_seat,
    legal_actions_for)
from tichu_engine.state import (
    DragonGivePending, GameState, MahjongWishPending, SchupfenPending, schupfen_start_state)
from tichu_eval.play_full import _with_callers
from tichu_training.action_space import legal_mask, play_intent_index
from tichu_training.concrete_resolver import resolution_cost_fn
from tichu_training.featurizer import featurize

KINDS = [Single, Pair, Triple, FullHouse, PairStep, Straight, FourOfAKindBomb, StraightFlushBomb]


def bits(cards) -> int:
    return sum(1 << card_slot(c) for c in cards)


def seats(s) -> int:
    return sum(1 << x for x in s)


def encode(a) -> bytes:
    """14 bytes: kind, rank, length, extra, out-of-turn bomb, 0, cards."""
    bomb = isinstance(a, BombInterrupt)
    if bomb:
        a = a.bomb
    if isinstance(a, Pass):
        f = (8, 0, 0, 0)
    elif isinstance(a, MahjongWish):
        f = (9, a.rank or 0, 0, 0)
    elif isinstance(a, DragonGive):
        f = (10, a.target, 0, 0)
    elif isinstance(a, SchupfenPass):
        f = (11, *(card_slot(c) for c in (a.to_next, a.to_partner, a.to_previous)))
    else:
        kind, rank, length, extra = KINDS.index(type(a)), a.rank, getattr(a, "length", 0), 0
        if isinstance(a, Single):
            rank = 0 if rank != rank else int(rank * 2)
            extra = int(a.as_rank is not None)
        elif isinstance(a, FullHouse):
            extra = a.pair.rank
        elif isinstance(a, Straight):
            extra = a.phoenix_as_rank or 0
        return struct.pack("<6BQ", kind, rank, length, extra, bomb, 0, bits(_cards_in(a)))
    return struct.pack("<6BQ", *f, bomb, 0, 0)


def state_bytes(state: GameState) -> bytes:
    p, t, r = state.public, state.public.trick, state.public.rich_history
    pend = p.pending_decision
    v = [p.current_player, *p.hand_sizes, *p.scores,
         -1 if t.leader is None else t.leader, seats(t.passes), trick_point_value(t),
         p.mahjong_wish or 0]
    if pend is None:
        v += [0, 0, 0]
    elif isinstance(pend, SchupfenPending):
        v += [1, sum(s is not None for s in pend.submitted), 0]
    elif isinstance(pend, DragonGivePending):
        v += [2, pend.winner, pend.points]
    else:
        v += [3, pend.player, 0]
    v += [*p.round_points_by_player, *p.out_order, *[-1] * (4 - len(p.out_order)),
          seats(p.tichu_callers), seats(p.grand_tichu_callers)]
    v += [bits(x) for x in p.played_cards_by_player] + [bits(x) for x in state.hands]
    for row in state.schupfen_received:
        v += [255 if c is None else card_slot(c) for c in (row or (None,) * 3)]
    for rows in (r.declined_ctx, r.declined_counts, r.declined_lengths,
                 p.lead_summary_by_player, p.pass_stats_by_player):
        v += [x for row in rows for x in row]
    v += [*r.declined_stake, *r.declined_bomb, *r.lead_high_single, *r.card_play_order,
          r.plays_so_far]
    v += [seats(i for i, x in enumerate(row) if x) for rows in (r.wish_void, r.wish_soft) for row in rows]
    top = b"\xff" * 14 if t.top_combination is None else encode(t.top_combination)
    return struct.pack(f"<{len(v)}q", *v) + top


def legal_bytes(private, legal) -> bytes:
    if private.public.pending_decision is not None:
        return b"".join(sorted(encode(a) for a in legal))
    cost = resolution_cost_fn(private.hand)
    rows = []
    for a in legal:
        try:
            i = play_intent_index(a)
        except ValueError:
            i = -1
        rows.append(encode(a) + struct.pack("<hBB", i, *cost(a)))
    return b"".join(sorted(rows))


def mask_bytes(private, legal) -> bytes:
    hands = [frozenset()] * 4
    hands[private.player] = private.hand
    return legal_mask("play", GameState(hands=tuple(hands), public=private.public),
                      private.player, cached_actions=frozenset(legal)).tobytes()


def deal(rng) -> tuple:
    deck = list(range(56))
    if rng.random() < 0.5:
        rng.shuffle(deck)
    else:
        if rng.random() < 0.5:  # by rank, for fours of a kind; else by suit
            deck.sort(key=lambda c: (c % 13, c) if c < 52 else (rng.random() * 13, c))
        for _ in range(rng.randrange(2, 14)):
            i, j = rng.randrange(56), rng.randrange(56)
            deck[i], deck[j] = deck[j], deck[i]
        cut = rng.randrange(56)
        deck = deck[cut:] + deck[:cut]
    return tuple(frozenset(slot_to_card(c) for c in deck[i * 14:i * 14 + 14]) for i in range(4))


def random_move(rng, private, legal):
    if isinstance(private.public.pending_decision, SchupfenPending):
        return SchupfenPass(*rng.sample(sorted(private.hand, key=card_slot), 3))
    legal = sorted(legal, key=encode)
    groups: dict = {}
    for a in legal:
        groups.setdefault(type(a), []).append(a)
    if Pass in groups and len(groups) > 1 and rng.random() < 0.5:
        del groups[Pass]
    return rng.choice(groups[rng.choice(sorted(groups, key=lambda t: t.__name__))])


def record(out, rng, agent, seen: Counter) -> None:
    hands = deal(rng)
    scores = (rng.randrange(-40, 200) * 5, rng.randrange(-40, 200) * 5)
    grand = frozenset(s for s in range(4) if rng.random() < 0.1)
    state = schupfen_start_state(hands, grand_tichu_callers=grand, start_scores=scores)
    out.write(struct.pack("<4Q2iB", *(bits(h) for h in hands), *scores, seats(grand)))
    windows, callers, asked, done = BombWindows(), set(), set(grand), False
    while not done:
        actor, in_window = windows.next_actor(state)
        private, pending = state.private_view(actor), state.public.pending_decision
        schupfen = isinstance(pending, SchupfenPending)
        legal = [] if schupfen else list(legal_actions_for(private))
        action = agent.act(private) if agent else random_move(rng, private, legal)
        if pending is None and not isinstance(action, Pass) and actor not in asked:
            asked.add(actor)
            if rng.random() < 0.15:
                callers.add(actor)
                state = _with_callers(state, tichu=frozenset(callers))
                private = state.private_view(actor)
                out.write(struct.pack("<BB", 1, actor))
        crc = [zlib.crc32(x) for x in (
            legal_bytes(private, legal), featurize(private).astype("<f4").tobytes(),
            mask_bytes(private, legal) if pending is None else b"")]
        # What the rounds covered.
        before = state.public
        seen["steps"] += 1
        seen[type(action).__name__] += 1
        if in_window and pending is None:
            seen["window asked"] += 1
            if actor == before.current_player and is_bomb_window_seat(before, actor):
                seen["Dragon owner asked" + ("" if isinstance(action, Pass) else ", bombed")] += 1
        if before.mahjong_wish and pending is None and legal and not in_window:
            if before.trick.top_combination is not None and not any(isinstance(a, Pass) for a in legal):
                seen["wish forces a play"] += 1
        if pending is None and not isinstance(action, Pass):
            cards = _cards_in(getattr(action, "bomb", action))
            if len(cards) == len(private.hand) and any(getattr(c, "name", "") == "mahjong" for c in cards):
                seen["out with the Mahjong"] += 1
            if isinstance(action, Single) and action.as_rank == 1.5:
                seen["Phoenix on the Mahjong"] += 1
        order = before.out_order
        state, done, _ = windows.apply(state, action, actor, in_window)
        if done and sum(1 for h in state.hands if h) >= 2:
            seen["slam"] += 1
        out.write(struct.pack("<BBB3I", 2, actor, in_window, *crc) + encode(action)
                  + struct.pack("<IB", zlib.crc32(state_bytes(state)), done))
    out.write(b"\0")
    seen["rounds"] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export")
    args = ap.parse_args()
    agent = None
    if args.export:
        from tichu_training.ppo.pmcpa import build_export_agent
        agent = build_export_agent(export_dir=args.export)
    rng, seen = random.Random(args.seed), Counter()
    with open(args.out, "wb") as out:
        for _ in range(args.rounds):
            record(out, rng, agent, seen)
    print(dict(sorted(seen.items())))


if __name__ == "__main__":
    main()

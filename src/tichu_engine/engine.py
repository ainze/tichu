"""Tichu state-transition engine.

`step(state, action)` applies one action and returns the next state. It validates
that the action is legal, removes played cards from the actor's hand, advances
the turn (skipping players who have passed or who are out of cards), and resolves
the trick when only the leader remains.

Trick resolution at this stage only changes `current_player` and clears the
trick. Point scoring, Dog-to-partner, Dragon-give, Mahjong-wish declaration, and
out-of-turn bomb interrupts are handled in their own sub-slices.
"""

from dataclasses import replace

from tichu_engine.cards import Card, DOG, DRAGON, MAHJONG, PHOENIX, SpecialCard
from tichu_engine.combinations import CardOrSpecial, Single, combo_type_and_rank
from tichu_engine.card_slots import card_slot
from tichu_engine.rich_history import RichHistory, context_for
from tichu_engine.legality import (
    ConcreteAction,
    BombInterrupt,
    Combination,
    DragonGive,
    MahjongWish,
    PASS,
    Pass,
    SchupfenPass,
    legal_actions,
    legal_bomb_interrupts,
)
from tichu_engine.legality import _cards_in
from tichu_engine.state import (
    DragonGivePending,
    GameState,
    MahjongWishPending,
    NUM_PLAYERS,
    Play,
    PublicState,
    SchupfenPending,
    Trick,
)


def step(
    state: GameState, action: ConcreteAction, *, legal: frozenset | None = None,
) -> tuple[GameState, float, bool, dict]:
    """Apply an action; return (next_state, reward, done, info).

    Raises ValueError if the action is not legal in the given state.

    `legal`, if given, must be `legal_actions(state)` for this same state — a
    caller that already enumerated it (the co-train rollout's forced-play check)
    passes it in so the validation does not run the beat filter a second time.
    """
    # BombInterrupt is validated separately because it comes from a non-current player.
    if isinstance(action, BombInterrupt):
        if action.bomb not in legal_bomb_interrupts(state, action.player):
            raise ValueError(f"BombInterrupt {action!r} is not legal in this state")
        return _apply_bomb_interrupt(state, action)

    pending = state.public.pending_decision
    if isinstance(pending, SchupfenPending):
        # Checked directly: the enumerated set is every ordered triple of distinct
        # in-hand cards (2184 SchupfenPass objects for a full hand), built only to
        # test membership of one — the rollout's single largest engine cost.
        if not _is_legal_schupfen(state, action):
            raise ValueError(f"action {action!r} is not legal in this state")
    elif action not in (legal if legal is not None else legal_actions(state)):
        raise ValueError(f"action {action!r} is not legal in this state")

    # Pending-decision actions short-circuit normal play.
    if isinstance(action, DragonGive):
        assert isinstance(pending, DragonGivePending)
        new_scores = _add_to_team(state.public.scores, _team_of(action.target), pending.points)
        new_round_points = _add_to_player(
            state.public.round_points_by_player, action.target, pending.points
        )
        # The winner held the decision (see the DragonGivePending branch below);
        # the lead now goes to them, or — if they went out with the Dragon — to
        # the next clockwise seat that still has cards.
        next_public = replace(
            state.public,
            current_player=_next_active_from(pending.winner, state.public.hand_sizes),
            scores=new_scores,
            round_points_by_player=new_round_points,
            pending_decision=None,
        )
        new_state = replace(state, public=next_public)
        # Capture done BEFORE finalising: _finalise_round resets out_order, after
        # which _round_done_state no longer recognises a slam (fewer than 3 hands
        # empty) and would wrongly report done=False.
        done = _round_done_state(new_state)
        if done:
            new_state = _finalise_round(new_state)
        return new_state, 0.0, done, {}

    if isinstance(action, SchupfenPass):
        assert isinstance(pending, SchupfenPending)
        return _apply_schupfen(state, action, pending)

    if isinstance(action, MahjongWish):
        assert isinstance(pending, MahjongWishPending)
        # Now advance the turn that was deferred by the Mahjong play.
        wisher = pending.player
        next_player, _ = _advance_or_resolve(
            trick=state.public.trick,
            hand_sizes=state.public.hand_sizes,
            current=wisher,
        )
        next_public = replace(
            state.public,
            current_player=next_player,
            mahjong_wish=action.rank,
            pending_decision=None,
        )
        new_state = replace(state, public=next_public)
        # If the Mahjong play ended the round (wisher went out via the last
        # play), finalise now — the wish is moot but Tichu/Grand-Tichu bonuses
        # still need to be applied.
        done = _round_done_state(new_state)  # capture before finalise resets out_order
        if done:
            # The Mahjong-play branch defers everything to this handler, so the
            # round-ends-mid-trick scoring that step() does for ordinary plays
            # must happen here too: the trick goes to whoever holds its top.
            # (The top is the Mahjong play itself, never a Dragon single.)
            trick = state.public.trick
            if trick.leader is not None:
                points = trick_point_value(trick)
                new_state = replace(
                    new_state,
                    public=replace(
                        new_state.public,
                        scores=_add_to_team(
                            new_state.public.scores, _team_of(trick.leader), points
                        ),
                        round_points_by_player=_add_to_player(
                            new_state.public.round_points_by_player, trick.leader, points
                        ),
                        trick=Trick.empty(),
                    ),
                )
            new_state = _finalise_round(new_state)
        return new_state, 0.0, done, {}

    current = state.public.current_player

    # Dog short-circuits normal trick mechanics: lead passes to partner, trick clears.
    if isinstance(action, Single) and action.card is DOG:
        dog_declined, dog_lead, dog_pass, dog_rich = _fold_decision(
            state.public, current, action
        )
        next_hands = _remove_from_hand(state.hands, current, frozenset({DOG}))
        next_hand_sizes = tuple(len(h) for h in next_hands)
        partner = _partner_target(partner=(current + 2) % NUM_PLAYERS, hand_sizes=next_hand_sizes)  # type: ignore[arg-type]
        new_out_order = state.public.out_order
        if (
            state.public.hand_sizes[current] > 0
            and next_hand_sizes[current] == 0
            and current not in new_out_order
        ):
            new_out_order = new_out_order + (current,)
        next_public = replace(
            state.public,
            current_player=partner,
            hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
            trick=Trick.empty(),
            out_order=new_out_order,
            played_cards_this_round=state.public.played_cards_this_round | {DOG},
            played_cards_by_player=_add_played_by(
                state.public.played_cards_by_player, current, frozenset({DOG})
            ),
            declined_top_by_player=dog_declined,
            lead_summary_by_player=dog_lead,
            pass_stats_by_player=dog_pass,
            rich_history=dog_rich,
        )
        new_state = replace(state, hands=next_hands, public=next_public)
        done = _round_done_state(new_state)  # capture before finalise resets out_order
        if done:
            new_state = _finalise_round(new_state)
        return new_state, 0.0, done, {}  # type: ignore[arg-type]

    if isinstance(action, Pass):
        next_trick = state.public.trick.add_pass(current)
        next_hands = state.hands
        played_cards: frozenset[CardOrSpecial] = frozenset()
    else:
        played_cards = frozenset(_cards_in(action))
        next_hands = _remove_from_hand(state.hands, current, played_cards)
        next_trick = state.public.trick.add_play(player=current, combination=action)

    next_played_cards_this_round = state.public.played_cards_this_round | played_cards
    next_played_by = _add_played_by(
        state.public.played_cards_by_player, current, played_cards
    )
    next_declined, next_lead_summary, next_pass_stats, next_rich = _fold_decision(
        state.public, current, action
    )

    next_hand_sizes = tuple(len(h) for h in next_hands)

    # A play that contains Mahjong defers turn advancement: the player owes a
    # wish-rank declaration (or decline) before anyone else acts. The Mahjong
    # can be the player's last card (e.g., in a closing straight ending in
    # Mahjong), so we still need to track out_order here — otherwise a slam
    # whose first-out completed it via a Mahjong-play goes undetected. We do
    # NOT call _finalise_round even when the round is done: BSW sometimes logs
    # a "Wunsch:X" line after a Mahjong-last-card play, and the MahjongWish
    # handler takes responsibility for finalising in that case. So `done` is
    # always False here: the round is only over (and scored) once the wish
    # step has run, and callers that stop on `done` must not stop before it.
    if not isinstance(action, Pass) and MAHJONG in _cards_in(action):
        new_out_order = state.public.out_order
        prev_sizes = state.public.hand_sizes
        for p in range(NUM_PLAYERS):
            if prev_sizes[p] > 0 and next_hand_sizes[p] == 0 and p not in new_out_order:
                new_out_order = new_out_order + (p,)
        next_public = replace(
            state.public,
            hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
            trick=next_trick,
            out_order=new_out_order,
            pending_decision=MahjongWishPending(player=current),
            played_cards_this_round=next_played_cards_this_round,
            played_cards_by_player=next_played_by,
            declined_top_by_player=next_declined,
            lead_summary_by_player=next_lead_summary,
            pass_stats_by_player=next_pass_stats,
            rich_history=next_rich,
        )
        return replace(state, hands=next_hands, public=next_public), 0.0, False, {}

    # Advance turn or resolve trick.
    next_player, resolved_trick = _advance_or_resolve(
        trick=next_trick,
        hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
        current=current,
    )

    # If the trick just resolved, award its points to the leader's team —
    # or defer the decision when the trick was won by the Dragon. The trick
    # "resolves" either via the normal pass-around (resolved_trick.leader is
    # None) or because the round ends mid-trick: when 3 of 4 players are out,
    # no further plays are possible and BSW credits the trick to whoever holds
    # the current top combination.
    new_scores = state.public.scores
    new_round_points = state.public.round_points_by_player
    new_pending: object | None = None
    info: dict = {}
    trick_resolved = next_trick.leader is not None and resolved_trick.leader is None
    round_ends_mid_trick = (
        next_trick.leader is not None
        and resolved_trick.leader is not None
        and _round_done(next_hand_sizes)  # type: ignore[arg-type]
    )
    if trick_resolved or round_ends_mid_trick:
        winner = next_trick.leader
        points = trick_point_value(next_trick)
        # Surface the trick winner (always the trick leader, even when the
        # Dragon defers the *points* to a DragonGive) for eval telemetry and
        # future reward shaping. `info` was a reserved-but-empty Gym-style slot.
        info = {"trick_winner": winner, "trick_points": points}
        top = next_trick.top_combination
        if isinstance(top, Single) and top.card is DRAGON:
            new_pending = DragonGivePending(winner=winner, points=points)
            # The Dragon's winner decides who gets it, even after going out with
            # it. Every driver asks `current_player`, so hand it the decision;
            # the DragonGive step moves the lead on.
            next_player = winner
        else:
            new_scores = _add_to_team(new_scores, _team_of(winner), points)
            new_round_points = _add_to_player(new_round_points, winner, points)
        if round_ends_mid_trick:
            resolved_trick = Trick.empty()

    new_wish = state.public.mahjong_wish
    if not isinstance(action, Pass):
        new_wish = _wish_after_play(new_wish, action)  # type: ignore[arg-type]

    # Track who has just gone out (hand became empty this step) so we can
    # apply slam / redistribution rules at end-of-round.
    new_out_order = state.public.out_order
    prev_sizes = state.public.hand_sizes
    for p in range(NUM_PLAYERS):
        if prev_sizes[p] > 0 and next_hand_sizes[p] == 0 and p not in new_out_order:
            new_out_order = new_out_order + (p,)

    next_public = replace(
        state.public,
        current_player=next_player,
        hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
        trick=resolved_trick,
        scores=new_scores,
        round_points_by_player=new_round_points,
        out_order=new_out_order,
        mahjong_wish=new_wish,
        pending_decision=new_pending,  # type: ignore[arg-type]
        played_cards_this_round=next_played_cards_this_round,
        played_cards_by_player=next_played_by,
        declined_top_by_player=next_declined,
        lead_summary_by_player=next_lead_summary,
        pass_stats_by_player=next_pass_stats,
        rich_history=next_rich,
    )
    new_state = replace(state, hands=next_hands, public=next_public)
    # Capture done before finalise resets out_order (else a slam — partner pair
    # out, fewer than 3 hands empty — re-checks as not-done and reports False).
    done = new_pending is None and _round_done_state(new_state)
    if done:
        new_state = _finalise_round(new_state)
    return new_state, 0.0, done, info  # type: ignore[arg-type]


def final_pass_window(state: GameState) -> tuple[GameState, tuple[int, ...]] | None:
    """The final-pass Bomb Window, asked BEFORE the current seat's Pass is stepped
    (ADR-0047; rulebook FAQ: "When 3 players pass in turn order, any player may
    bomb before the trick is considered over").

    `step` resolves a trick inside the closing Pass, so this moment has no state
    of its own. When the current seat's Pass would close the trick, return
    `(closing, seats)`: `closing` is the state after that Pass with the trick
    still open and the turn back with the trick's owner (`trick.leader`), and
    `seats` are the seats with a bomb that beats the top, asked in turn order from
    the passer's left (the passer last). The owner is not asked: it is the seat to
    act in `closing`, and it would win the trick and can lead its bomb. The one
    exception is a trick topped by a single Dragon (ADR-0048): winning it means
    giving it away, so its owner is asked, first, and may bomb its own Dragon.

    A bomb is stepped on `closing` as a `BombInterrupt`. If every seat declines,
    the driver steps the Pass on `state` itself. Returns None when the Pass would
    not close the trick, or when no seat may bomb.
    """
    public = state.public
    trick = public.trick
    if public.pending_decision is not None or trick.top_combination is None:
        return None
    passer = public.current_player
    passed = trick.add_pass(passer)
    _next, resolved = _advance_or_resolve(
        trick=passed, hand_sizes=public.hand_sizes, current=passer,
    )
    if resolved.leader is not None:
        return None  # the Pass does not close the trick
    declined, lead, pass_stats, rich = _fold_decision(public, passer, PASS)
    closing = replace(state, public=replace(
        public,
        current_player=trick.leader,
        trick=passed,
        declined_top_by_player=declined,
        lead_summary_by_player=lead,
        pass_stats_by_player=pass_stats,
        rich_history=rich,
    ))
    seats = tuple(
        seat
        for seat in ((passer + offset) % NUM_PLAYERS for offset in range(1, NUM_PLAYERS + 1))
        if legal_bomb_interrupts(closing, seat)
    )
    if not seats:
        return None
    return closing, seats


def _play_fulfils_wish(combo: Combination, wish_rank: int) -> bool:
    """True if `combo` contains a natural card of the wished rank (Phoenix
    substitution doesn't count)."""
    for c in _cards_in(combo):
        if isinstance(c, Card) and c.rank == wish_rank:
            return True
    return False


def _wish_after_play(wish: int | None, combo: Combination) -> int | None:
    """The Mahjong wish left standing after `combo` is played: cleared once any
    play fulfils it. The one rule for on-turn plays and out-of-turn bombs alike."""
    if wish is not None and _play_fulfils_wish(combo, wish):
        return None
    return wish


def _round_done(hand_sizes: tuple[int, int, int, int]) -> bool:
    """A round ends when 3 of the 4 players have emptied their hands (normal)."""
    return sum(1 for s in hand_sizes if s == 0) >= 3


def _round_done_state(state: GameState) -> bool:
    """A round ends on the normal condition, OR on a slam: the first two
    players to go out are partners."""
    if _round_done(state.public.hand_sizes):
        return True
    out_order = state.public.out_order
    if (
        len(out_order) >= 2
        and _team_of(out_order[0]) == _team_of(out_order[1])
    ):
        return True
    return False


def _team_of(player: int) -> int:
    """Players 0 and 2 form team 0; players 1 and 3 form team 1."""
    return player % 2


def _add_to_team(scores: tuple[int, int], team: int, points: int) -> tuple[int, int]:
    new = list(scores)
    new[team] += points
    return (new[0], new[1])


def _add_to_player(
    points: tuple[int, int, int, int], player: int, delta: int
) -> tuple[int, int, int, int]:
    new = list(points)
    new[player] += delta
    return (new[0], new[1], new[2], new[3])


def _add_played_by(
    prev: tuple[frozenset, frozenset, frozenset, frozenset],
    seat: int,
    cards: frozenset,
) -> tuple[frozenset, frozenset, frozenset, frozenset]:
    """v6 (ADR-0038): record `cards` as played by `seat`. No-op for an empty
    set (a Pass), so callers can pass it unconditionally."""
    if not cards:
        return prev
    new = list(prev)
    new[seat] = new[seat] | cards
    return (new[0], new[1], new[2], new[3])


def _single_lead_rank(action: object) -> int | None:
    """The natural rank (2..14) of a Single lead, else None — used to track each
    seat's lowest single-card lead. Specials (Mahjong/Dog/Phoenix/Dragon) are
    not naturals and return None."""
    if isinstance(action, Single) and isinstance(action.card, Card):
        r = action.card.rank
        if 2 <= r <= 14:
            return r
    return None


def _combo_length(combo: object) -> int:
    """Declared length of a variable-length Combination, else 0.

    `combo.length` — pairs for a PairStep, cards for a Straight — matching the
    featurizer's own `length` subfield. NOT the raw card count: that would make a
    3-long PairStep (6 cards) indistinguishable from a 6-long Straight.
    """
    length = getattr(combo, "length", None)
    return int(length) if isinstance(length, int) else 0


def _fold_decision(public: PublicState, seat: int, action: object) -> tuple:
    """v6 (ADR-0028 B-core): fold one Play/Pass Decision by `seat` into the
    decline / lead / pass accumulators — the canonical definition of these
    channels, read out by the featurizer for policy and belief alike.
    A Pass records the declined top (per type) and bumps pass + decision counts;
    a play leading a fresh Trick bumps lead count (and lowest single lead).
    v7 (ADR-0044) folds the Rich History Block in the same pass — one traversal,
    one definition, so the two can never disagree about what a Decision was.

    Returns (declined_top_by_player, lead_summary_by_player, pass_stats_by_player,
    rich_history)."""
    declined = [list(x) for x in public.declined_top_by_player]
    lead = [list(x) for x in public.lead_summary_by_player]
    passes = [list(x) for x in public.pass_stats_by_player]
    rich = public.rich_history
    passes[seat][1] += 1  # every Decision counts toward pass pressure's denominator
    # v7: stamp play ORDER onto each card played. `_cards_in` is the only safe
    # unwrap — a BombInterrupt is not a Combination and raises, so the bomb fold
    # site passes `action.bomb`, never the interrupt itself.
    if not isinstance(action, Pass):
        rich = rich.with_play(card_slot(c) for c in _cards_in(action))
    if isinstance(action, Pass):
        passes[seat][0] += 1
        tr = combo_type_and_rank(public.trick.top_combination)
        if tr is None:
            # A Bomb (or the Dog) — no (type, rank) among the six non-bomb Intent
            # types, which is exactly why v6 drops it. v7 counts it instead of
            # discarding it.
            if public.trick.top_combination is not None:
                rich = rich.with_declined_bomb(seat)
        else:
            tidx, rank = tr
            declined[seat][tidx] = max(declined[seat][tidx], rank)
            # v7: the same decline, but keyed by WHO was winning — the context
            # v6's `declined_top` collapses away — plus frequency, the declined
            # combination's length, and what the Trick was worth.
            rich = rich.with_decline(
                seat, tidx, context_for(seat, public.trick.leader), rank,
                length=_combo_length(public.trick.top_combination),
                stakes=trick_point_value(public.trick),
            )
    elif public.trick.leader is None:  # a play leading a fresh Trick
        lead[seat][0] += 1
        rank = _single_lead_rank(action)
        if rank is not None:
            lead[seat][1] = rank if lead[seat][1] == 0 else min(lead[seat][1], rank)
            rich = rich.with_lead_single(seat, rank)  # v7: the high end too
        # v7: a lead that does NOT fulfil an active wish PROVES the seat is void
        # in the wished rank — on a lead every Combination in hand is legal, so
        # holding it would have forced a wish-fulfilling play. This is the only
        # case that qualifies; see `RichHistory.with_proven_void`.
        wish = public.mahjong_wish
        if wish is not None and not _play_fulfils_wish(action, wish):
            rich = rich.with_proven_void(seat, wish)

    # v7: EVIDENCE — any Decision that passed up a chance to fulfil an active
    # wish. Broader than the proof above (it includes Passes and follows, where
    # the seat may hold the rank in no legal action) and deliberately kept in its
    # own channel so the certainty is never diluted by the guess.
    wish = public.mahjong_wish
    if wish is not None:
        declined_the_wish = isinstance(action, Pass) or not _play_fulfils_wish(
            action, wish
        )
        if declined_the_wish:
            rich = rich.with_wish_evidence(seat, wish)
    return (
        tuple(tuple(x) for x in declined),
        tuple(tuple(x) for x in lead),
        tuple(tuple(x) for x in passes),
        rich,
    )


def _finalise_round(state: GameState) -> GameState:
    """Apply end-of-round adjustments to scores.

    Rules:
      * Doppelsieg (slam): if the first two players to go out are on the same
        team, that team gets +200 instead of any card-point distribution. The
        mid-round card-point accumulation (which was already added to scores)
        is undone.
      * Otherwise, the last player still holding cards transfers:
          - their accumulated trick points to the first-out player's team
          - the point value of their remaining hand to the opposing team
      * Each Tichu caller: +100 if first-out, -100 otherwise.
      * Each Grand Tichu caller: +200 if first-out, -200 otherwise.

    Round-only state (round_points_by_player, out_order, tichu/grand_tichu
    callers) is reset for the next round.
    """
    public = state.public
    out_order = public.out_order
    first_out = out_order[0] if out_order else 0
    last_in_candidates = [p for p in range(NUM_PLAYERS) if state.hands[p]]
    last_in = last_in_candidates[0] if last_in_candidates else None

    scores = public.scores
    # Slam check: first two out are on the same team.
    is_slam = (
        len(out_order) >= 2
        and _team_of(out_order[0]) == _team_of(out_order[1])
    )
    if is_slam:
        # Undo card-point distribution (we credited mid-round to scores).
        round_team_points = [0, 0]
        for p in range(NUM_PLAYERS):
            round_team_points[_team_of(p)] += public.round_points_by_player[p]
        scores = (scores[0] - round_team_points[0], scores[1] - round_team_points[1])
        # Slam bonus.
        winning_team = _team_of(out_order[0])
        scores = _add_to_team(scores, winning_team, 200)
    else:
        if last_in is not None:
            # Last-in's collected tricks transfer to first-out's team.
            last_in_points = public.round_points_by_player[last_in]
            last_in_team = _team_of(last_in)
            first_out_team = _team_of(first_out)
            if last_in_team != first_out_team:
                scores = _add_to_team(scores, last_in_team, -last_in_points)
                scores = _add_to_team(scores, first_out_team, last_in_points)
            # Last-in's hand value transfers to opponent team.
            hand_points = sum(_card_value(c) for c in state.hands[last_in])
            opposing_team = 1 - last_in_team
            scores = _add_to_team(scores, opposing_team, hand_points)

    # Tichu / Grand Tichu effects.
    for caller in public.tichu_callers:
        bonus = 100 if caller == first_out else -100
        scores = _add_to_team(scores, _team_of(caller), bonus)
    for caller in public.grand_tichu_callers:
        bonus = 200 if caller == first_out else -200
        scores = _add_to_team(scores, _team_of(caller), bonus)

    next_public = replace(
        public,
        scores=scores,
        round_points_by_player=(0, 0, 0, 0),
        out_order=(),
        tichu_callers=frozenset(),
        grand_tichu_callers=frozenset(),
        played_cards_this_round=frozenset(),
        played_cards_by_player=(frozenset(), frozenset(), frozenset(), frozenset()),
        declined_top_by_player=((0, 0, 0, 0, 0, 0),) * 4,
        lead_summary_by_player=((0, 0),) * 4,
        pass_stats_by_player=((0, 0),) * 4,
        # v7 (ADR-0044): round-only, like the v6 accumulators above. A void
        # proven in this Round says nothing about the next — the hands are new.
        rich_history=RichHistory(),
    )
    return GameState(hands=state.hands, public=next_public)


_CARD_RANK_POINTS = {5: 5, 10: 10, 13: 10}
_SPECIAL_POINTS = {DRAGON: 25, PHOENIX: -25}


def _card_value(card: CardOrSpecial) -> int:
    if isinstance(card, SpecialCard):
        return _SPECIAL_POINTS.get(card, 0)
    return _CARD_RANK_POINTS.get(card.rank, 0)


def trick_point_value(trick: Trick) -> int:
    """Sum of card points in the given Trick pile — the single source of the
    scoring mapping (5->5, 10->10, K->10, Dragon->+25, Phoenix->-25). Reused by
    the v7 featurizer's `trick_point_value` feature (ADR-0039)."""
    from tichu_engine.legality import _cards_in  # local import to avoid cycle

    total = 0
    for play in trick.plays:
        for c in _cards_in(play.combination):  # type: ignore[arg-type]
            total += _card_value(c)
    return total


def _is_legal_schupfen(state: GameState, action: object) -> bool:
    """`action in legal_actions(state)` for a SchupfenPending state, without the
    enumeration: three pairwise-distinct cards from the current player's hand."""
    if not isinstance(action, SchupfenPass):
        return False
    hand = state.hands[state.public.current_player]
    a, b, c = action.to_next, action.to_partner, action.to_previous
    return a in hand and b in hand and c in hand and a != b and a != c and b != c


def _apply_schupfen(
    state: GameState, action: SchupfenPass, pending: SchupfenPending
) -> tuple[GameState, float, bool, dict]:
    """Record one player's schupfen pass. When all four have submitted, exchange
    the cards and set the current player to the Mahjong holder."""
    current = state.public.current_player
    cards = (action.to_next, action.to_partner, action.to_previous)
    new_submitted = list(pending.submitted)
    new_submitted[current] = cards

    if all(s is not None for s in new_submitted):
        new_hands = [set(h) for h in state.hands]
        for sender in range(NUM_PLAYERS):
            sent = new_submitted[sender]
            for c in sent:
                new_hands[sender].discard(c)
        for sender in range(NUM_PLAYERS):
            sent = new_submitted[sender]
            for offset, c in zip((1, 2, 3), sent):
                new_hands[(sender + offset) % NUM_PLAYERS].add(c)
        frozen_hands = tuple(frozenset(h) for h in new_hands)
        starting = next(p for p, h in enumerate(frozen_hands) if MAHJONG in h)
        next_public = replace(
            state.public,
            current_player=starting,
            hand_sizes=tuple(len(h) for h in frozen_hands),  # type: ignore[arg-type]
            pending_decision=None,
        )
        # v6 (ADR-0038): record each seat's received-card provenance, relative-seat
        # ordered [from_next, from_partner, from_previous]. Seat r receives the
        # to_previous card from its next seat, the to_partner card from its
        # partner, and the to_next card from its previous seat.
        received = tuple(
            (
                new_submitted[(r + 1) % NUM_PLAYERS][2],  # from_next
                new_submitted[(r + 2) % NUM_PLAYERS][1],  # from_partner
                new_submitted[(r + 3) % NUM_PLAYERS][0],  # from_previous
            )
            for r in range(NUM_PLAYERS)
        )
        return GameState(hands=frozen_hands, public=next_public, schupfen_received=received), 0.0, False, {}

    next_public = replace(
        state.public,
        current_player=(current + 1) % NUM_PLAYERS,
        pending_decision=SchupfenPending(submitted=tuple(new_submitted)),
    )
    return GameState(hands=state.hands, public=next_public), 0.0, False, {}


def _apply_bomb_interrupt(state: GameState, action: BombInterrupt) -> tuple[GameState, float, bool, dict]:
    """Apply an out-of-turn bomb. The bomber becomes the new trick leader; previously
    passed players are cleared (everyone gets to react to the new top); turn advances
    clockwise from the bomber."""
    bomb_declined, bomb_lead, bomb_pass, bomb_rich = _fold_decision(
        state.public, action.player, action.bomb
    )
    played_cards = frozenset(_cards_in(action.bomb))  # type: ignore[arg-type]
    next_hands = _remove_from_hand(state.hands, action.player, played_cards)
    next_hand_sizes = tuple(len(h) for h in next_hands)
    bombed_trick = Trick(
        plays=state.public.trick.plays + (Play(player=action.player, combination=action.bomb),),
        leader=action.player,
        passes=frozenset(),  # reset: everyone may react to the new top
    )
    next_player, resolved_trick = _advance_or_resolve(
        trick=bombed_trick,
        hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
        current=action.player,
    )
    new_scores = state.public.scores
    new_round_points = state.public.round_points_by_player
    new_pending: object | None = None
    info: dict = {}
    trick_resolved = bombed_trick.leader is not None and resolved_trick.leader is None
    round_ends_mid_trick = (
        bombed_trick.leader is not None
        and resolved_trick.leader is not None
        and _round_done(next_hand_sizes)  # type: ignore[arg-type]
    )
    if trick_resolved or round_ends_mid_trick:
        winner = bombed_trick.leader
        points = trick_point_value(bombed_trick)
        info = {"trick_winner": winner, "trick_points": points}
        new_scores = _add_to_team(new_scores, _team_of(winner), points)
        new_round_points = _add_to_player(new_round_points, winner, points)
        if round_ends_mid_trick:
            resolved_trick = Trick.empty()

    new_out_order = state.public.out_order
    prev_sizes = state.public.hand_sizes
    for p in range(NUM_PLAYERS):
        if prev_sizes[p] > 0 and next_hand_sizes[p] == 0 and p not in new_out_order:
            new_out_order = new_out_order + (p,)

    next_public = replace(
        state.public,
        current_player=next_player,
        hand_sizes=next_hand_sizes,  # type: ignore[arg-type]
        trick=resolved_trick,
        scores=new_scores,
        round_points_by_player=new_round_points,
        out_order=new_out_order,
        mahjong_wish=_wish_after_play(state.public.mahjong_wish, action.bomb),  # type: ignore[arg-type]
        pending_decision=new_pending,  # type: ignore[arg-type]
        played_cards_this_round=state.public.played_cards_this_round | played_cards,
        played_cards_by_player=_add_played_by(
            state.public.played_cards_by_player, action.player, played_cards
        ),
        declined_top_by_player=bomb_declined,
        lead_summary_by_player=bomb_lead,
        pass_stats_by_player=bomb_pass,
        rich_history=bomb_rich,
    )
    new_state = replace(state, hands=next_hands, public=next_public)
    # Capture done before finalise resets out_order (else a slam — partner pair
    # out, fewer than 3 hands empty — re-checks as not-done and reports False).
    done = new_pending is None and _round_done_state(new_state)
    if done:
        new_state = _finalise_round(new_state)
    return new_state, 0.0, done, info  # type: ignore[arg-type]


def _partner_target(partner: int, hand_sizes: tuple[int, int, int, int]) -> int:
    """When the Dog passes lead to partner: partner if they hold cards, else the
    next player clockwise who does."""
    if hand_sizes[partner] > 0:
        return partner
    for offset in range(1, NUM_PLAYERS):
        p = (partner + offset) % NUM_PLAYERS
        if hand_sizes[p] > 0:
            return p
    return partner  # defensive: should never happen unless all hands are empty


def _remove_from_hand(
    hands: tuple[frozenset[CardOrSpecial], ...],
    player: int,
    cards: frozenset[CardOrSpecial],
) -> tuple[frozenset[CardOrSpecial], ...]:
    new_hands = list(hands)
    new_hands[player] = hands[player] - cards
    return tuple(new_hands)


def _advance_or_resolve(
    trick: Trick,
    hand_sizes: tuple[int, int, int, int],
    current: int,
) -> tuple[int, Trick]:
    """Advance to the next eligible player, or resolve the trick.

    A trick resolves when, after passing the turn forward, the next player would
    be the leader (every other in-trick player has passed). In that case the
    trick clears and play continues from the leader.
    """
    leader = trick.leader
    # If no leader yet (empty trick, shouldn't happen after a play/pass), just advance.
    if leader is None:
        return (current + 1) % NUM_PLAYERS, trick

    # Walk forward from current+1, skipping passed-out and empty-hand players.
    for offset in range(1, NUM_PLAYERS + 1):
        p = (current + offset) % NUM_PLAYERS
        if p == leader:
            # All others have passed — trick resolves. If the leader is out of
            # cards (they won the trick by going out), pass the lead to the next
            # clockwise player who still has cards.
            return _next_active_from(leader, hand_sizes), Trick.empty()
        if p in trick.passes:
            continue
        if hand_sizes[p] == 0:
            continue
        return p, trick
    # Defensive fallback: should never reach here because the loop always hits the leader.
    return _next_active_from(leader, hand_sizes), Trick.empty()


def _next_active_from(start: int, hand_sizes: tuple[int, int, int, int]) -> int:
    """Return `start` if they have cards, else the next clockwise player who does.
    If every player is out, returns `start` — the round-end check then fires."""
    if hand_sizes[start] > 0:
        return start
    for offset in range(1, NUM_PLAYERS):
        p = (start + offset) % NUM_PLAYERS
        if hand_sizes[p] > 0:
            return p
    return start

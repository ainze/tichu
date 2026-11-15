"""Per-round Call-example emit — the single source of truth shared by the
standalone `ParquetCallDataset` and the consolidated `parse_bsw` pass.

[ADR-0020](../../../docs/adr/0020-one-parse-pass-many-task-bundles.md) chose
*share-not-mirror* for the call tasks: rather than copy the emit loop into the
consolidated pass (as ADR-0016 did for BC), both paths import these functions.
Living in their own module keeps the conflict surface in `call_training.py`
small for the in-flight Tichu train/val-split work.

* `grand_tichu_examples_for_round` — parse-bound: a synthetic deal-time
  `GameState` from `pre_deal_hands` (8 cards), one example per seat. No replay.
* `tichu_examples_for_round` — replay-bound: takes a **passed-in**
  `ReplayResult` and featurises each seat at its first non-Pass Play state
  ([ADR-0018](../../../docs/adr/0018-tichu-call-featurises-at-first-non-pass-play.md)).
  The consolidated pass hands it the round's *full* replay (already computed
  for Parquet validation); the standalone dataset hands it an early-stopped
  replay. Both yield the same examples — the first-non-Pass-Play states are
  identical whether or not the replay continued past them (pinned by
  `test_call_emit.py`).
"""

from __future__ import annotations

import random

from tichu_training.bc.call_training import CallExample


def grand_caller_order(parsed_round) -> tuple[int, ...]:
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


def grand_tichu_examples_for_round(
    parsed_round,
    *,
    skill_lookup: dict[str, int],
    neutral_decile: int,
    sample_weight: float,
    game_id: str = "",
    round_id: int = 0,
    start_scores: tuple[int, int] = (0, 0),
) -> list[CallExample]:
    """One CallExample per seat at the synthetic deal-time (8-card) state.

    `current_player` is the seat being featurized: at v8 the Seat To Act at
    the Grand Tichu decision is "me" (ADR-0046 point 2), matching the rollout
    and `play_full_round`. `game_id`/`round_id` flow onto each example
    (game-level split key + bundle provenance). `start_scores` is the game
    score at the start of the round (#104).

    `grand_tichu_callers` is the callers this seat saw before deciding, per
    `visible_grand_callers` (#103): earlier lines for a caller, a seeded random
    slot for a non-caller. Never the seat's own call (that is the label)."""
    from tichu_engine.state import GameState, PublicState, Trick
    from tichu_training.featurizer import featurize

    callers = parsed_round.grand_tichu_callers
    order = grand_caller_order(parsed_round)
    out: list[CallExample] = []
    for seat in range(4):
        public = PublicState(
            current_player=seat,
            hand_sizes=(8, 8, 8, 8),
            scores=start_scores,
            trick=Trick.empty(),
            pending_decision=None,
            grand_tichu_callers=visible_grand_callers(
                order, seat, game_id=game_id, round_index=parsed_round.round_index,
            ),
        )
        state = GameState(hands=parsed_round.pre_deal_hands, public=public)
        private = state.private_view(seat)
        features = featurize(private)
        handle = parsed_round.handles[seat]
        skill = skill_lookup.get(handle, neutral_decile)
        if skill is None:  # nullable lookup (consolidated pass); default neutral
            skill = neutral_decile
        out.append(CallExample(
            features=features,
            target=int(seat in callers),
            skill_decile=skill,
            sample_weight=sample_weight,
            game_id=game_id,
            round_id=round_id,
        ))
    return out


def tichu_examples_for_round(
    parsed_round,
    replay,
    *,
    skill_lookup: dict[str, int],
    neutral_decile: int,
    sample_weight: float,
    game_id: str = "",
    round_id: int = 0,
) -> list[CallExample]:
    """One CallExample per seat, featurised at the seat's first non-Pass Play
    state (ADR-0018). Consumes the `replay` it is given — the caller decides
    whether that is a full or early-stopped `ReplayResult`; the first
    non-Pass-Play states are identical either way."""
    from tichu_training.featurizer import featurize, mask_self_tichu_call

    callers = parsed_round.tichu_callers
    first_play_state_for_seat: dict[int, object] = {}
    for (parsed_action, _concrete), pre_state in zip(
        replay.decisions, replay.pre_decision_states,
    ):
        if pre_state is None:
            continue  # phantom pass / call-passthrough
        if parsed_action.kind != "play":
            continue  # excludes pass (the C-wide rule), schupfen, wish, …
        seat = parsed_action.player
        if seat in first_play_state_for_seat:
            continue
        first_play_state_for_seat[seat] = pre_state
    out: list[CallExample] = []
    for seat in range(4):
        pre_state = first_play_state_for_seat.get(seat)
        if pre_state is None:
            continue  # seat never made a non-Pass Play this round (rare)
        private = pre_state.private_view(seat)  # type: ignore[attr-defined]
        features = featurize(private)
        # `pub.tichu_callers` at the first-play snapshot already contains this
        # seat's own call (the regular Tichu window closes when the seat plays
        # its first card). Slot `tichu_callers[seat]` IS the label — mask it
        # out or the classifier trivially solves the task. (Ported from main's
        # label-leak fix; PR #27.) At v8 the own bit is relative slot 0.
        mask_self_tichu_call(features)
        handle = parsed_round.handles[seat]
        skill = skill_lookup.get(handle, neutral_decile)
        if skill is None:  # nullable lookup (consolidated pass); default neutral
            skill = neutral_decile
        out.append(CallExample(
            features=features,
            target=int(seat in callers),
            skill_decile=skill,
            sample_weight=sample_weight,
            game_id=game_id,
            round_id=round_id,
        ))
    return out

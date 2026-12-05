"""FROZEN v7 featurizer - verbatim copy of `featurizer.py` at the parent of the
v8 featurizer commit (integration base b683c2d). DO NOT EDIT to track v8; its
whole job is to reproduce the 824-dim v7 Feature Vector byte-for-byte so a
v7-trained export (the served cotrain-v7 champion) can play in a v8 process in
the promotion gate and eval (ADR-0046 point 9), injected through
`MLAgent(featurizer=featurizer_v7_frozen)`. Pinned against a golden captured from
the live v7 code by `tests/training/featurizer/test_featurizer_v7_frozen.py`.

It reads only pre-v8 state fields, so it stays faithful as long as v8 only ADDS
state fields. The original v7 docstring follows.

Featurizer (v6): PrivateState → fixed-shape float32 ndarray.

Pure function. No I/O, no globals, no hash-seed-sensitive ordering. Output
shape is `(FEATURIZER_OUTPUT_DIM,)` for every legal PrivateState (including
pending-decision phases).

Section layout is documented in `SECTION_DIMS`. The trick-top-combo section
uses a 50-dim union-of-fields layout
(`intent_kind[8] + primary_rank[15] + secondary_rank[13] + length[13]
+ phoenix_used[1]`) — see `TRICK_TOP_COMBO_SUBFIELDS` and
[ADR-0017](../../docs/adr/0017-featurizer-v4-compact-trick-top-combo.md).

v4 over v3: replaces the 1,809-dim one-hot over the v1 Action Space with
a 50-dim compact encoding. 1,223 of the 1,809 v3 slots were phoenix-
variants that each fire ~1 in tens of thousands of rows; their marginal
information vs `seen_cards[phoenix]` and `(primary_rank, length)` is
~zero. Net dim: 1,983 → 224 (−89%). Per-row at f32: 7.7 KB → 0.9 KB
(8.85× smaller bundle). v3 checkpoints are not loadable against v4 —
the version pin catches this.

v3 over v2 (kept for context): dropped `play_history` (14,472 dims),
`schupfen_received` (168 dims — rules violation, ADR-0015), and
`phoenix_played` (1 dim — redundant with `seen_cards`).
"""

import numpy as np

from tichu_engine.cards import Card, DOG, DRAGON, MAHJONG, PHOENIX, SpecialCard, Suit
from tichu_engine.rich_history import NUM_WISH_RANKS
from tichu_engine.state import (
    DragonGivePending,
    MahjongWishPending,
    PrivateState,
    PublicState,
    SchupfenPending,
)
from tichu_training.action_space import (
    ACTION_SPACE_SIZE,
    play_intent_index,
)


FEATURIZER_VERSION: str = "v7"

# v6 (ADR-0038): drops aggregate `seen_cards[56]`, adds per-player
# `played_by[4][56]` (relative-seat [self, next, partner, previous]), re-adds
# self-only `schupfen_received[3][56]`, adds ADR-0028 B-core cross-Trick
# negative-info channels (`declined_top[18]`, `lead_summary[6]`,
# `pass_pressure[3]`), and `trick_leader[4]`. 224 → 591. v5 checkpoints/bundles
# are not loadable against v6 — the version pin catches this.
#
# v5 == v4 feature *content* (kept for context): the bump was a deliberate
# version-stamp realignment (ADR-0022) with no featurizer change.
#
# v4: trick_top_combo is a 50-dim union-of-fields layout, NOT a one-hot
# over the v1 Action Space. The action-space dependency is severed on
# the input side; the play head still outputs ACTION_SPACE_SIZE logits.
# See ADR-0017.
TRICK_TOP_COMBO_SUBFIELDS: dict[str, int] = {
    "intent_kind": 8,       # Single/Pair/Triple/FullHouse/PairStep/Straight/FourBomb/SFBomb
    "primary_rank": 15,     # slot 0 = Mahjong (rank 1); 1..13 = ranks 2..14; 14 = Dragon
    "secondary_rank": 13,   # FullHouse pair_rank only; slots 0..12 = ranks 2..14
    "length": 13,           # PairStep / Straight / SFBomb; slots 0..12 = lengths 2..14
    "phoenix_used": 1,      # 1 iff Phoenix participates in the combo
}

# Section sizes — exact dims, ordered for the output concatenation.
SECTION_DIMS: dict[str, int] = {
    "own_hand": 56,
    "hand_sizes": 4,
    "team_scores": 2,
    "round_points": 4,
    "out_order": 16,
    "tichu_callers": 4,
    "grand_tichu_callers": 4,
    "mahjong_wish": 15,
    "current_player": 4,
    "phase": 5,
    "trick_top_combo": sum(TRICK_TOP_COMBO_SUBFIELDS.values()),
    "trick_passes": 4,
    "trick_leader": 4,        # v6: who led the current trick, relative-seat
    "played_by": 4 * 56,      # v6: per-player provenance, relative-seat planes
    "schupfen_received": 3 * 56,  # v6: self-only, 3 give-directions × 56
    "declined_top": 3 * 6,    # v6 (ADR-0028 B-core): 3 opp × 6 intent-types
    "lead_summary": 3 * 2,    # v6 (ADR-0028 B-core): 3 opp × (tricks_led, low-lead)
    "pass_pressure": 3 * 1,   # v6 (ADR-0028 B-core): 3 opp × pass-fraction
    # ---- v7 (ADR-0044): the Rich History Block, 233 dims. -------------------
    # APPEND-ONLY. Everything above is the v6 layout and `featurize(...)[:591]`
    # must stay byte-identical to it — that invariant is what lets a v6
    # Checkpoint (the served cpfix3328) act in a v7 rollout/gate behind a
    # v6-View Prefix slice, and what makes the v6-equivalent control arm
    # provable. Never insert or reorder above this line; pinned by
    # tests/training/featurizer/test_v7_additive_prefix.py.
    #
    # The first nine supersede the three B-core sections above (kept: dropping
    # them would cost the prefix, which is worth far more than 27 dims). Laid
    # out per-CHANNEL (3 opp × k), matching the v6 convention — `rich_history`'s
    # own per-opponent interleaving is a pure input permutation a dense trunk
    # cannot distinguish, so house layout wins.
    "declined_ctx": 3 * 18,      # 3 opp × 6 intent-types × {partner/opp/none} winning
    "declined_count": 3 * 6,     # 3 opp × times declined, per intent-type
    "declined_len": 3 * 2,       # 3 opp × max length declined (PairStep, Straight)
    "declined_bomb": 3 * 1,      # 3 opp × times declined to beat a Bomb
    "declined_stakes": 3 * 1,    # 3 opp × richest Trick declined
    "wish_void": 3 * 13,         # 3 opp × ranks 2..14 — PROVEN void (led under a wish)
    "wish_soft": 3 * 13,         # 3 opp × ranks 2..14 — evidence only, NOT proof
    "lead_profile": 3 * 3,       # 3 opp × (tricks_led, lowest single, highest single)
    "pressure_profile": 3 * 2,   # 3 opp × (pass fraction, decision count)
    "card_play_time": 56,        # normalised play order per card slot
}
FEATURIZER_OUTPUT_DIM: int = sum(SECTION_DIMS.values())

# v7 (ADR-0044). The v6 contract, frozen as a constant: `featurize(...)[:V6_DIM]`
# is byte-identical to a v6 Feature Vector. Read by the v6-View Prefix slice that
# keeps v6 Checkpoints (the served cpfix3328) playable inside a v7 process.
V6_FEATURIZER_OUTPUT_DIM: int = 591
_RICH_HISTORY_SECTIONS: tuple[str, ...] = (
    "declined_ctx", "declined_count", "declined_len", "declined_bomb",
    "declined_stakes", "wish_void", "wish_soft", "lead_profile",
    "pressure_profile", "card_play_time",
)
_RICH_HISTORY_DIM: int = sum(SECTION_DIMS[s] for s in _RICH_HISTORY_SECTIONS)
assert FEATURIZER_OUTPUT_DIM == V6_FEATURIZER_OUTPUT_DIM + _RICH_HISTORY_DIM

# v6 (ADR-0028 B-core): fixed cap to normalise a per-opponent tricks-led count
# into [0, 1]. A Round has at most a handful of tricks per seat in practice;
# the cap only needs to bound the ratio, not be exact.
LEAD_TRICKS_CAP: int = 14


def _compute_section_offsets() -> dict[str, int]:
    offsets: dict[str, int] = {}
    cursor = 0
    for name, dim in SECTION_DIMS.items():
        offsets[name] = cursor
        cursor += dim
    return offsets


# Section-name → starting index in the output array. Lets callers reach
# into a specific section (e.g. for task-specific masking) without
# duplicating the layout.
SECTION_OFFSETS: dict[str, int] = _compute_section_offsets()


def mask_self_tichu_call(features: np.ndarray, seat: int) -> None:
    """Zero `seat`'s own bit in the `tichu_callers` section, in-place.

    Required when the features feed a *Tichu-call classifier*: the seat
    decides whether to call before its first card play, but engine state
    at the seat's first non-Pass Play (the call-classifier featurise
    moment, per ADR-0018) already reflects that decision in
    `pub.tichu_callers`. Without masking, slot `tichu_callers[seat]`
    *is* the label → trivial 100% accuracy. The other three seats' bits
    stay set: they are legitimate public context (opponents' calls).
    """
    if not 0 <= seat < 4:
        raise ValueError(f"seat must be in 0..3, got {seat}")
    features[SECTION_OFFSETS["tichu_callers"] + seat] = 0.0


# Sections whose `featurize()` output is a continuous ratio (negatives
# possible) rather than a 0/1 indicator. Every *other* section is written
# as exactly 1.0 (one-hot / multi-hot), so the materialised bundle bit-packs
# all indicator columns and stores only these as float. This is the single
# source of truth for the binary/continuous split; the materialised writer
# records the resulting column list into the bundle manifest, and the reader
# reconstructs the dense (D,) vector from it. Changing the featurizer layout
# bumps FEATURIZER_VERSION, which the bundle pin already enforces. See
# [ADR-0019](../../docs/adr/0019-bit-pack-materialised-bundle.md).
CONTINUOUS_SECTIONS: frozenset[str] = frozenset(
    {
        "hand_sizes", "team_scores", "round_points",
        # v6 (ADR-0028 B-core): normalised ratios, not 0/1 indicators.
        "declined_top", "lead_summary", "pass_pressure",
        # v7 (ADR-0044): the Rich History Block is mostly normalised ratios.
        # 155 continuous dims here; the two wish channels are the only 0/1
        # indicators in the block (78 dims) and stay bit-packable. This split
        # drives the bundle's on-disk size directly — a continuous column costs
        # float32 (4 bytes/row), an indicator costs one BIT.
        "declined_ctx", "declined_count", "declined_len", "declined_bomb",
        "declined_stakes", "lead_profile", "pressure_profile",
        "card_play_time",
    }
)


def _continuous_feature_columns() -> tuple[int, ...]:
    cols: list[int] = []
    cursor = 0
    for name, dim in SECTION_DIMS.items():
        if name in CONTINUOUS_SECTIONS:
            cols.extend(range(cursor, cursor + dim))
        cursor += dim
    return tuple(cols)


# Ascending column indices of the continuous (non-bit-packable) features.
# For v4 this is (56..65): hand_sizes[4] + team_scores[2] + round_points[4].
CONTINUOUS_FEATURE_COLUMNS: tuple[int, ...] = _continuous_feature_columns()

# Internal offsets inside the 50-dim trick_top_combo section.
_OFF_INTENT_KIND = 0
_OFF_PRIMARY_RANK = _OFF_INTENT_KIND + TRICK_TOP_COMBO_SUBFIELDS["intent_kind"]
_OFF_SECONDARY_RANK = _OFF_PRIMARY_RANK + TRICK_TOP_COMBO_SUBFIELDS["primary_rank"]
_OFF_LENGTH = _OFF_SECONDARY_RANK + TRICK_TOP_COMBO_SUBFIELDS["secondary_rank"]
_OFF_PHOENIX_USED = _OFF_LENGTH + TRICK_TOP_COMBO_SUBFIELDS["length"]

# intent_kind slot per combination type — matches action_space canonical order.
_KIND_SINGLE = 0
_KIND_PAIR = 1
_KIND_TRIPLE = 2
_KIND_FULL_HOUSE = 3
_KIND_PAIR_STEP = 4
_KIND_STRAIGHT = 5
_KIND_FOUR_BOMB = 6
_KIND_SF_BOMB = 7


# Card slot mapping lives in `tichu_training.card_slots` (torch-free, public)
# so the Schupfen Network's encoder and decoder both pull from one source.
# Re-export the forward direction under the historic private name so call
# sites inside this module keep their existing form.
from tichu_training.card_slots import card_slot as _card_slot  # noqa: E402


# ---------------------------------------------------------------------------
# Combination → action-space index.
# ---------------------------------------------------------------------------


_SUIT_NAME = {
    Suit.JADE: "jade",
    Suit.SWORD: "sword",
    Suit.PAGODA: "pagoda",
    Suit.STAR: "star",
}


def _combination_to_action_index(combo: object) -> int | None:
    """Map an engine combination to the canonical action-space index.

    Thin null-tolerant wrapper over ``play_intent_index`` (the canonical
    concrete→Intent resolver in ``action_space``). Returns None for cases
    the v1 action space cannot represent (e.g. FullHouse with Phoenix in
    both triple and pair) so the featurizer can zero the slot rather than
    crash.
    """
    if combo is None:
        return None
    try:
        return play_intent_index(combo)
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# featurize
# ---------------------------------------------------------------------------


def featurize(private_state: PrivateState) -> np.ndarray:
    out = np.zeros(FEATURIZER_OUTPUT_DIM, dtype=np.float32)
    cursor = 0
    pub: PublicState = private_state.public

    # 1. Own hand (56 dims).
    for card in private_state.hand:
        out[cursor + _card_slot(card)] = 1.0
    cursor += SECTION_DIMS["own_hand"]

    # 2. Hand sizes / 14.
    for i in range(4):
        out[cursor + i] = pub.hand_sizes[i] / 14.0
    cursor += SECTION_DIMS["hand_sizes"]

    # 3. Team scores / 1000.
    out[cursor] = pub.scores[0] / 1000.0
    out[cursor + 1] = pub.scores[1] / 1000.0
    cursor += SECTION_DIMS["team_scores"]

    # 4. Round points / 100.
    for i in range(4):
        out[cursor + i] = pub.round_points_by_player[i] / 100.0
    cursor += SECTION_DIMS["round_points"]

    # 5. Out-order one-hot: 4 slots × 4 seats. Each slot encodes who finished in that position.
    for i in range(4):
        if i < len(pub.out_order):
            seat = pub.out_order[i]
            if 0 <= seat < 4:
                out[cursor + i * 4 + seat] = 1.0
    cursor += SECTION_DIMS["out_order"]

    # 6. Tichu callers.
    for seat in pub.tichu_callers:
        if 0 <= seat < 4:
            out[cursor + seat] = 1.0
    cursor += SECTION_DIMS["tichu_callers"]

    # 7. Grand Tichu callers.
    for seat in pub.grand_tichu_callers:
        if 0 <= seat < 4:
            out[cursor + seat] = 1.0
    cursor += SECTION_DIMS["grand_tichu_callers"]

    # 8. Mahjong wish: ranks 2..14 = 13 dims, slot 13 = "no wish active", slot 14 = "wish fulfilled / N/A".
    wish = pub.mahjong_wish
    if wish is None:
        out[cursor + 13] = 1.0
    elif 2 <= wish <= 14:
        out[cursor + (wish - 2)] = 1.0
    else:
        out[cursor + 14] = 1.0
    cursor += SECTION_DIMS["mahjong_wish"]

    # 9. Current player one-hot.
    if 0 <= pub.current_player < 4:
        out[cursor + pub.current_player] = 1.0
    cursor += SECTION_DIMS["current_player"]

    # 10. Phase one-hot.
    phase_idx = _phase_index(pub)
    out[cursor + phase_idx] = 1.0
    cursor += SECTION_DIMS["phase"]

    # 11. Trick top combo: v4 union-of-fields layout. See ADR-0017.
    top = pub.trick.top_combination
    if top is not None:
        _emit_trick_top_combo(out, cursor, top)
    cursor += SECTION_DIMS["trick_top_combo"]

    # 12. Trick passes one-hot.
    for seat in pub.trick.passes:
        if 0 <= seat < 4:
            out[cursor + seat] = 1.0
    cursor += SECTION_DIMS["trick_passes"]

    # 13. Trick leader (v6): who led the current trick, in relative-seat order
    # [self, next, partner, previous]. All-zero on an empty trick. ADR-0038.
    leader = pub.trick.leader
    if leader is not None and 0 <= leader < 4:
        out[cursor + (leader - private_state.player) % 4] = 1.0
    cursor += SECTION_DIMS["trick_leader"]

    # 14. played_by (v6): per-player provenance planes, relative-seat ordered
    # [self, next, partner, previous]. Each played card sits in exactly one
    # plane (the seat that played it). ADR-0038.
    for seat in range(4):
        plane_base = cursor + ((seat - private_state.player) % 4) * 56
        for card in pub.played_cards_by_player[seat]:
            out[plane_base + _card_slot(card)] = 1.0
    cursor += SECTION_DIMS["played_by"]

    # 15. schupfen_received (v6): self-only — the acting seat's three received
    # cards, by relative give-direction [from_next, from_partner, from_previous].
    # ADR-0038. All-zero before the schupfen exchange resolves.
    for direction, card in enumerate(private_state.schupfen_received):
        if card is not None:
            out[cursor + direction * 56 + _card_slot(card)] = 1.0
    cursor += SECTION_DIMS["schupfen_received"]

    # 16. declined_top (v6, ADR-0028 B-core): per opponent (relative-seat
    # [next, partner, previous]) × 6 non-bomb intent types, the max primary
    # rank that opponent declined to beat, normalised rank/14.
    for rel in range(1, 4):  # next, partner, previous
        seat = (private_state.player + rel) % 4
        seat_declines = pub.declined_top_by_player[seat]
        for t in range(6):
            out[cursor + (rel - 1) * 6 + t] = seat_declines[t] / 14.0
    cursor += SECTION_DIMS["declined_top"]

    # 17. lead_summary (v6, ADR-0028 B-core): per opponent (relative-seat),
    # tricks_led / cap and lowest single-lead rank / 14.
    for rel in range(1, 4):
        seat = (private_state.player + rel) % 4
        tricks_led, lowest_single = pub.lead_summary_by_player[seat]
        out[cursor + (rel - 1) * 2] = tricks_led / LEAD_TRICKS_CAP
        out[cursor + (rel - 1) * 2 + 1] = lowest_single / 14.0
    cursor += SECTION_DIMS["lead_summary"]

    # 18. pass_pressure (v6, ADR-0028 B-core): per opponent (relative-seat),
    # fraction of that opponent's play decisions that were Passes.
    for rel in range(1, 4):
        seat = (private_state.player + rel) % 4
        n_pass, n_dec = pub.pass_stats_by_player[seat]
        out[cursor + (rel - 1)] = n_pass / n_dec if n_dec else 0.0
    cursor += SECTION_DIMS["pass_pressure"]

    # 19. The v7 Rich History Block (ADR-0044): a pure read-out of the engine's
    # accumulator, relative-seat ordered (next / partner / previous) and
    # normalised, with the raw values kept in engine state per the v6 convention.
    # Self is excluded — this is a per-OPPONENT projection.
    rich = pub.rich_history
    opponents = tuple((private_state.player + rel) % 4 for rel in (1, 2, 3))

    for i, seat in enumerate(opponents):  # declined_ctx: 18 per opponent
        base = cursor + i * 18
        for slot, raw in enumerate(rich.declined_ctx[seat]):
            out[base + slot] = raw / 14.0
    cursor += SECTION_DIMS["declined_ctx"]

    for i, seat in enumerate(opponents):  # declined_count: 6 per opponent
        base = cursor + i * 6
        for t in range(6):
            out[base + t] = min(rich.declined_count(seat, t), 10) / 10.0
    cursor += SECTION_DIMS["declined_count"]

    for i, seat in enumerate(opponents):  # declined_len: PairStep, Straight
        base = cursor + i * 2
        for slot, raw in enumerate(rich.declined_lengths[seat]):
            out[base + slot] = raw / 14.0
    cursor += SECTION_DIMS["declined_len"]

    for i, seat in enumerate(opponents):
        out[cursor + i] = min(rich.declined_bomb_count(seat), 5) / 5.0
    cursor += SECTION_DIMS["declined_bomb"]

    for i, seat in enumerate(opponents):
        out[cursor + i] = min(max(rich.declined_stakes(seat), 0), 25) / 25.0
    cursor += SECTION_DIMS["declined_stakes"]

    for i, seat in enumerate(opponents):  # wish_void: PROVEN, 13 ranks
        base = cursor + i * NUM_WISH_RANKS
        for slot, flag in enumerate(rich.wish_void[seat]):
            out[base + slot] = float(flag)
    cursor += SECTION_DIMS["wish_void"]

    for i, seat in enumerate(opponents):  # wish_soft: EVIDENCE, never proof
        base = cursor + i * NUM_WISH_RANKS
        for slot, flag in enumerate(rich.wish_soft[seat]):
            out[base + slot] = float(flag)
    cursor += SECTION_DIMS["wish_soft"]

    for i, seat in enumerate(opponents):  # lead_profile: count, low, HIGH
        tricks_led, lowest_single = pub.lead_summary_by_player[seat]
        base = cursor + i * 3
        out[base] = tricks_led / LEAD_TRICKS_CAP
        out[base + 1] = lowest_single / 14.0
        out[base + 2] = rich.lead_max_single(seat) / 14.0
    cursor += SECTION_DIMS["lead_profile"]

    for i, seat in enumerate(opponents):  # pressure_profile: fraction, volume
        n_pass, n_dec = pub.pass_stats_by_player[seat]
        base = cursor + i * 2
        out[base] = n_pass / n_dec if n_dec else 0.0
        out[base + 1] = min(n_dec, 20) / 20.0
    cursor += SECTION_DIMS["pressure_profile"]

    # card_play_time: RECENCY, not an absolute index — normalising by the plays
    # so far keeps it comparable across Rounds of different lengths.
    total_plays = rich.plays_so_far
    if total_plays:
        for slot, idx in enumerate(rich.card_play_order):
            if idx:
                out[cursor + slot] = idx / total_plays
    cursor += SECTION_DIMS["card_play_time"]

    assert cursor == FEATURIZER_OUTPUT_DIM
    return out


def _phase_index(public: PublicState) -> int:
    pending = public.pending_decision
    if pending is None:
        return 0  # normal play
    if isinstance(pending, SchupfenPending):
        return 1
    if isinstance(pending, DragonGivePending):
        return 2
    if isinstance(pending, MahjongWishPending):
        return 3
    return 4  # terminal / unknown


def _emit_trick_top_combo(out: np.ndarray, cursor: int, combo: object) -> None:
    """Write the 50-dim trick_top_combo section for the given top combination.

    Caller guarantees `combo is not None`. Unrecognised shapes leave the
    section all-zero (defensive — matches v3 behaviour for shapes the
    encoder cannot represent).
    """
    # Deferred to avoid module-load cycle: tichu_engine.combinations does
    # not import featurizer, but the rest of tichu_engine pulls in modules
    # that import this one transitively when run through certain entry
    # points. Local import keeps the import graph clean.
    from tichu_engine.combinations import (
        FourOfAKindBomb, FullHouse, Pair, PairStep, Single, Straight,
        StraightFlushBomb, Triple,
    )

    if isinstance(combo, Single):
        card = combo.card
        out[cursor + _OFF_INTENT_KIND + _KIND_SINGLE] = 1.0
        # combo.rank is a float for Phoenix (1.5 lead, N+0.5 following) and
        # Dragon (25), an int for naturals (2..14) and Mahjong (1), and NaN
        # for Dog (which can never be a trick top in practice).
        r = combo.rank
        if r == 25:
            out[cursor + _OFF_PRIMARY_RANK + 14] = 1.0
        elif r == r:  # not NaN
            # int truncation collapses 1.5→1 (slot 0), N.5→N (slot N-1).
            out[cursor + _OFF_PRIMARY_RANK + (int(r) - 1)] = 1.0
        if card is PHOENIX:
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, Pair):
        out[cursor + _OFF_INTENT_KIND + _KIND_PAIR] = 1.0
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        if combo.a is PHOENIX or combo.b is PHOENIX:
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, Triple):
        out[cursor + _OFF_INTENT_KIND + _KIND_TRIPLE] = 1.0
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        if combo.a is PHOENIX or combo.b is PHOENIX or combo.c is PHOENIX:
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, FullHouse):
        out[cursor + _OFF_INTENT_KIND + _KIND_FULL_HOUSE] = 1.0
        out[cursor + _OFF_PRIMARY_RANK + (combo.triple.rank - 1)] = 1.0
        # secondary_rank slot R-2 = rank R for R in 2..14.
        out[cursor + _OFF_SECONDARY_RANK + (combo.pair.rank - 2)] = 1.0
        triple_has_phx = combo.triple.a is PHOENIX or combo.triple.b is PHOENIX or combo.triple.c is PHOENIX
        pair_has_phx = combo.pair.a is PHOENIX or combo.pair.b is PHOENIX
        if triple_has_phx or pair_has_phx:
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, PairStep):
        out[cursor + _OFF_INTENT_KIND + _KIND_PAIR_STEP] = 1.0
        # combo.rank is the start_rank (lowest pair's rank); combo.length is len(pairs).
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        out[cursor + _OFF_LENGTH + (combo.length - 2)] = 1.0
        if any(p.a is PHOENIX or p.b is PHOENIX for p in combo.pairs):
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, Straight):
        out[cursor + _OFF_INTENT_KIND + _KIND_STRAIGHT] = 1.0
        # combo.rank is the lowest effective rank (1 for mahjong-led).
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        out[cursor + _OFF_LENGTH + (combo.length - 2)] = 1.0
        if PHOENIX in combo.cards:
            out[cursor + _OFF_PHOENIX_USED] = 1.0
        return

    if isinstance(combo, FourOfAKindBomb):
        # FourOfAKindBomb cannot contain Phoenix (engine enforces this) — no
        # phoenix_used branch needed.
        out[cursor + _OFF_INTENT_KIND + _KIND_FOUR_BOMB] = 1.0
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        return

    if isinstance(combo, StraightFlushBomb):
        # StraightFlushBomb cannot contain Phoenix (engine enforces this).
        # Suit dropped from v4 encoding — see ADR-0017, zero beat-relevant signal.
        out[cursor + _OFF_INTENT_KIND + _KIND_SF_BOMB] = 1.0
        out[cursor + _OFF_PRIMARY_RANK + (combo.rank - 1)] = 1.0
        out[cursor + _OFF_LENGTH + (combo.length - 2)] = 1.0
        return

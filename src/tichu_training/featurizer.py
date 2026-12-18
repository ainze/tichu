"""Featurizer (v8): the layout of the Feature Vector.

The vector itself is computed in Rust (`rust/core/src/features.rs`, ADR-0050);
this module keeps its version, its sections and their offsets, which columns are
continuous, and the one edit training makes to a computed vector
(`mask_self_tichu_call`). Shape: `(FEATURIZER_OUTPUT_DIM,)`.

Section layout is documented in `SECTION_DIMS`. The trick-top-combo section
uses a 50-dim union-of-fields layout
(`intent_kind[8] + primary_rank[15] + secondary_rank[13] + length[13]
+ phoenix_used[1]`) — see `TRICK_TOP_COMBO_SUBFIELDS` and
[ADR-0017](../../docs/adr/0017-featurizer-v4-compact-trick-top-combo.md).

v8 over v7 (ADR-0046): non-additive, **Seat-Relative Encoding**. Every per-seat
section is ordered from the acting seat's point of view (me, next, partner,
previous; teams as mine, theirs), so rotating all four seats of a PrivateState
leaves the Feature Vector unchanged. `current_player` becomes the relative
**Seat To Act** (`seat_to_act`): "me" on an ordinary turn and at the Grand Tichu
decision, another seat in a Bomb Window poll. `declined_top`, `lead_summary` and
`pass_pressure` are dropped — each is a deterministic function of `declined_ctx`,
`lead_profile` and `pressure_profile`. 824 → 797. `schupfen_given[3][56]` (the
three cards the acting seat passed, #102) follows `schupfen_received`: 797 → 965.
No prefix of a v8 vector
reproduces a v6 or v7 one; v7 Checkpoints can no longer play.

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


FEATURIZER_VERSION: str = "v8"

# v8 (ADR-0046): Seat-Relative Encoding of the eight v4-era absolute-seat
# sections, `current_player` -> relative `seat_to_act`, and the 27-dim bounded
# cleanup (`declined_top`, `lead_summary`, `pass_pressure`). 824 -> 797. Plus
# `schupfen_given[3][56]` (#102, ADR-0046 point 4) after `schupfen_received`:
# 797 -> 965.
#
# v7 (ADR-0044): + the Rich History Block (233 dims), appended to v6.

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
    "seat_to_act": 4,         # v8: relative one-hot of the seat to act
    "phase": 5,
    "trick_top_combo": sum(TRICK_TOP_COMBO_SUBFIELDS.values()),
    "trick_passes": 4,
    "trick_leader": 4,        # v6: who led the current trick, relative-seat
    "played_by": 4 * 56,      # v6: per-player provenance, relative-seat planes
    "schupfen_received": 3 * 56,  # v6: self-only, 3 give-directions × 56
    "schupfen_given": 3 * 56,     # v8 (#102): self-only, [to_next, to_partner, to_previous] × 56
    # ---- The Rich History Block (v7, ADR-0044), 233 dims. --------------------
    # v8 (ADR-0046) ends the v7 append-only rule: the v6 B-core sections that
    # used to sit here (`declined_top`, `lead_summary`, `pass_pressure`) are
    # dropped because the channels below carry them exactly (proved in
    # tests/training/featurizer/test_featurize_v8.py). Laid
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

assert FEATURIZER_OUTPUT_DIM == 965

# The Rich History Block (ADR-0044): the per-opponent, round-long channels. All
# zero at the Grand Tichu and Schupfen Decisions (nothing has been played yet).
RICH_HISTORY_SECTIONS: tuple[str, ...] = (
    "declined_ctx", "declined_count", "declined_len", "declined_bomb",
    "declined_stakes", "wish_void", "wish_soft", "lead_profile",
    "pressure_profile", "card_play_time",
)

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


def mask_self_tichu_call(features: np.ndarray) -> None:
    """Zero the acting seat's own bit in the `tichu_callers` section, in-place.

    Required when the features feed a *Tichu-call classifier*: the seat
    decides whether to call before its first card play, but engine state
    at the seat's first non-Pass Play (the call-classifier featurise
    moment, per ADR-0018) already reflects that decision in
    `pub.tichu_callers`. Without masking, the own bit *is* the label →
    trivial 100% accuracy. The other three seats' bits stay set: they are
    legitimate public context (partner's and opponents' calls).

    v8 (ADR-0046): sections are seat-relative, so the own bit is always
    relative slot 0 ("me") — no seat argument.
    """
    features[SECTION_OFFSETS["tichu_callers"]] = 0.0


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

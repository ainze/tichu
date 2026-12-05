"""Representative PrivateStates for the frozen-v7 golden test.

`featurizer_v7_frozen` must reproduce the 824-dim v7 Feature Vector byte for byte
so v7 Checkpoints keep playing in a v8 process (ADR-0046 point 9). The golden
fixture `fixtures/v7_golden.npz` was captured from the LIVE v7 `featurize` just
before the v8 bump, over these states.

The three v6 golden states cover every v6 section; the fourth adds a populated
Rich History Block (every v7 channel non-zero), which the v6 states leave at the
defaults. Appending here invalidates the fixture — regenerate it deliberately,
and only from v7 code.
"""

from dataclasses import replace

from tichu_engine.rich_history import RichHistory

from .v6_golden_states import golden_states as v6_golden_states


def _rich_history_state():
    base = v6_golden_states()[1]  # seat 2 to act, mid-round, contested
    rich = RichHistory(
        declined_ctx=tuple(
            tuple((seat * 3 + slot) % 15 for slot in range(18)) for seat in range(4)
        ),
        wish_void=tuple(
            tuple(int((seat + r) % 5 == 0) for r in range(13)) for seat in range(4)
        ),
        declined_bomb=(0, 1, 3, 7),
        declined_counts=tuple(
            tuple((seat + t) % 12 for t in range(6)) for seat in range(4)
        ),
        declined_lengths=((0, 5), (3, 0), (4, 7), (2, 9)),
        declined_stake=(5, 30, 15, 0),
        lead_high_single=(14, 9, 0, 12),
        card_play_order=tuple((slot * 7) % 13 for slot in range(56)),
        plays_so_far=12,
        wish_soft=tuple(
            tuple(int((seat * 2 + r) % 4 == 1) for r in range(13)) for seat in range(4)
        ),
    )
    return replace(base, public=replace(base.public, rich_history=rich))


def golden_states():
    """Deterministic, order-stable; one fixture row per state."""
    return [*v6_golden_states(), _rich_history_state()]

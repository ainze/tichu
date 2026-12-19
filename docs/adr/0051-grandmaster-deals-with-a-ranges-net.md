# ADR-0051: Grandmaster deals its imagined hands with a ranges net

- **Status:** Accepted 2026-12-15. In the image (not deployed on that date).
- **Date:** 2026-12-15
- **Related:** [ADR-0049](0049-grandmaster-search-in-a-rust-service.md), [notes](../notes/2026-12-14-belief-weighted-deals.md)

## Context

Grandmaster (ADR-0049) imagines 64 deals of the hidden cards and plays each candidate
move out in all of them. The deals were uniform: every hand the other three seats could
hold was equally likely, whatever they had played. Priced against the real hands, uniform
deals misjudge a changed move by 9.5 points on average.

Weighing uniform deals by how likely each seat's past moves are under the net fixes much
of that (error 2.7), but needs 2,048 deals and about 3 seconds a move.

## Decision

1. **A ranges net deals the hands.** For the 17 slots (Dragon, Phoenix, Mahjong, Dog,
   then each rank Ace to 2) it predicts how many of those cards each of the other three
   seats holds, slot by slot, each split conditioned on the earlier ones. Suits are then
   dealt at random. Hard facts (hand sizes, the passed cards, a wish not followed) are
   respected exactly; impossible splits are masked out. `rust/core/src/ranges.rs`,
   `belief::deal_by_slots`.
2. **Same input as the play net** (the 965 v8 features of the seat that searches), trunk
   3×512, a head of 256 per slot, 35 possible splits per slot.
3. **Trained per play net**, on 2,000,000 positions of that net's self-play with the real
   hands known (`belief_test gen`, `scripts/train_ranges_net.py`, ten minutes on the
   GPU). It ships next to the four nets as `ranges.safetensors` in the export dir;
   `scripts/deploy.py` and `rust/Dockerfile` refuse an export without it.
4. **On by default in the image** (`TICHU_RANGES`). The Grandmaster model id gains
   `+ranges`, and `/health` reports `"ranges": true`. Without the variable the service
   deals uniformly, as before.

## Evidence

Pricing error against the real hands, 9,992 moves: uniform 9.5, weighing 2.7, ranges net
0.9. The real hands are 34 times more likely under the net than under uniform dealing
in bot games and 6.4 times in recorded human games. 64 deals take 14 ms.

Matches, every deal played twice with the teams swapped, points a round (95%):

| Match | Result | Deals |
|---|---|---|
| Grandmaster (uniform) against Master | +7.5 [+6.3, +8.7] | 10,000 |
| Ranges Grandmaster against Grandmaster (uniform) | +13.1 [+10.9, +15.3] | 5,000 |
| Ranges Grandmaster against Master | +23.4 [+21.6, +25.2] | 5,000 |
| Weighing Grandmaster (3 s a move) against Grandmaster (uniform) | +13.3 [+11.4, +15.2] | 5,000 |
| Master against iter15360 (v7, served before v8) | +9.2 [+5.7, +12.4] | 5,000 |
| **Ranges Grandmaster against iter15360** | **+28.1 [+24.8, +31.3]** | 5,000 |
| Grandmaster (uniform) against iter15360 | +14.8 [+11.3, +18.1] | same 5,000 |

The iter15360 matches ran through `scripts/bridge_match.py` (deleted in phase 6 of ADR-0050, kept at tag `pre-phase-6`; v7 in Python, the service
over HTTP); a control through the same bridge against Master gave +21.5 [+17.5, +25.3],
in line with the direct +23.4.

Searched moves cost about 75 ms on a busy desktop core, as before.

## Consequences

- Every new play net needs its own ranges net before it can be deployed: generate
  positions with `belief_test gen --weights <net>`, train, copy to the export dir.
- All numbers are bot against bot. The net reads human hands less well (6.4 times
  uniform, against 34 times for bots), so the gain against people may be smaller.
- The weighing (`belief.rs` `Weigher`) stays as a research tool; it is no stronger and
  40 times slower.

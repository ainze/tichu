# ADR-0055: Plays that differ only in suits are one option

- **Status:** Proposed 2026-12-23. Not deployed. The match found no difference in strength.
- **Date:** 2026-12-23
- **Related:** [ADR-0043](0043-concrete-resolver-bomb-preserving-tie-break.md), [ADR-0053](0053-game-review-scores-moves-with-the-value-search.md), [ADR-0054](0054-grandmaster-searches-wider.md)

## Context

A Game Review showed 3-3-3-10-10 three times, with three pairs of 10s, at +258, +258 and
+257. Value Search spent its alternatives the same way: 55% of searched Decisions had such
twins among their seven candidates, 21% of all candidates (15,186 Decisions, 400 rounds).

## Decision

1. Two plays are **one option** when they are the same combination and leave the hand the
   same number of cards per rank and the same cards in a straight flush
   (`cards::outcome`). Breaking a bomb in one of them keeps them apart.
2. Value Search and Game Review compare distinct options only. The places freed go to the
   policy's next different plays. Of a group, the search keeps the one the policy and the
   Resolver rank first; the review shows the player's own cards.
3. `Config::twins` brings the old behaviour back, for matches (`match --twins`).
4. `policy_rank` in a `/review` answer counts distinct options.

What this ignores: the nets see exact suits, so play-outs of two twins drift slightly apart
(the +257), and the seat that passed a card knows that exact card.

## Evidence

3,843 Decisions searched each way in the same deals, on the desktop: 12% less time
[9, 14] with the places refilled, 21% [19, 23] had they been left empty.

A match of 4,000 deals, fixed in advance, against ADR-0054's search with twins, both sides
with the 20M ranges net and the Endgame Solver: **+0.20 points a round [-1.11, +1.52]**, no
measurable difference. A search took 236 ms on average against 273 (14% less), and 1,367 ms
against 1,571 at the 95th percentile (13% less), on 8 desktop threads.

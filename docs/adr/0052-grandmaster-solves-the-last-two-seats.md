# ADR-0052: Grandmaster solves the last two seats exactly

- **Status:** Accepted 2026-12-20. In the image (not deployed on that date).
- **Date:** 2026-12-20
- **Related:** [ADR-0049](0049-grandmaster-search-in-a-rust-service.md), [ADR-0032](0032-owner-free-ev-probe-claim-solver.md), [notes](../notes/2026-12-20-endgame-solver.md)

## Context

Once two seats are out, the two left are opponents (partners out first and second are a
Slam, which ends the Round), and each knows the other's hand: it is the Unseen Cards. About
75% of Rounds get there. Grandmaster kept guessing: it compared three moves by the policy's
play-outs, in 64 copies of the same deal, and switched only for a lead of 10 points. Where
the choice mattered it picked a move that was not best in 3% of leads and 9% of follows.

## Decision

1. **An Endgame Solver** (`rust/core/src/endgame.rs`): alpha-beta over the engine's own
   `Round` to the end of the Round, in card points. It answers on-turn Plays, the Wish and
   the Dragon give. Bomb Windows keep the policy's answer; inside the tree they are exact.
2. **Grandmaster's move stands when it is exactly best.** In three of four Decisions several
   moves are. Against perfect play they are equal, but a fallible opponent gives more away
   after some than others, and taking just any of them lost to Grandmaster against the
   human-imitation net. If its move is not best, the policy's favourite best move is played.
3. **A limit on work, not on cards.** 900,000 positions a Decision, then Grandmaster's move
   stands. Hand size predicts time badly: an 18-card ending took 8 seconds, while 91% of
   endings took under 0.1. The table is bounded by the same number (see `endgame_memory.rs`).
4. **One play-out instead of 64** with two seats left: the deals are all the true one.
5. **Matches keep the table for a Round**; the service starts anew for each request.
6. The model id gains `+endgame`; `tichu_endgame_total` counts solved and given-up Decisions.

## Evidence

@@EVIDENCE@@

## Consequences

- The solver needs `out_order` in the request; without it the search's move stands.
- It assumes nothing about the opponent, so it needs no new training with a new net.
- Three seats left stay with Value Search. Playing a move that is best in all of 20
  imagined deals gained another +0.58 ± 0.33 in the prototype: the next step.

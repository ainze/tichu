# ADR-0053: Game Review scores a played move with the Value Search

- **Status:** Accepted 2026-12-22. Phase 0 (prototype and calibration).
- **Date:** 2026-12-22
- **Related:** [ADR-0049](0049-grandmaster-search-in-a-rust-service.md), [ADR-0051](0051-grandmaster-deals-with-a-ranges-net.md), [blunder mining](../notes/2026-06-11-blunder-mining-counterfactual-replay.md)

## Context

The website wants a review after a match, like a chess engine's: which moves were good,
which were mistakes. In Tichu the other hands are hidden, so a move cannot be judged by the
real deal: the 2026-06 blunder miner found that 96 to 99% of the gains an alternative shows
in the real deal vanish across deals the player could not rule out.

## Decision

1. **A move is judged from its seat's view.** The played move and the policy's next three
   choices are played to the end of the round in the same 64 imagined deals (the ranges net
   when it is loaded), with the policy on all seats: Grandmaster's Value Search without early
   stopping, all numbers returned (`core/src/review.rs`).
2. **Points lost** is the best candidate's mean minus the played move's, paired by deal, in
   round points (team minus opponents, bonuses included). Each candidate is also played once
   in the real deal when the hands are sent, which says whether a result was luck.
3. **Every decision a player makes** is reviewed: on-turn plays, the Mahjong Wish and the
   Dragon gift (the play-out already plays them; the policy's heads rank the options),
   out-of-turn bombs (against not bombing then: the bomb interrupts the trick, Pass lets play
   go on), the Schupfen (the play-out now starts at the Schupfen, the other seats passing by
   the Schupfen net; options are the net's pass and that pass with one card swapped for the
   next best) and Tichu and Grand Tichu calls (both answers played out; a Grand Tichu deals
   the other six cards and every other hand uniformly). The answer also gives each other
   seat's share of every card over the imagined deals.
4. **`POST /review`** serves it, in its own worker pool so reviews never delay a live
   Grandmaster move. The labels (Best, Inaccuracy, Mistake, Blunder, ...) are the website's;
   the service only reports numbers.
5. **`Weights::random` and `random_weights`** make small random nets of the served layout,
   for tests and for running the service without a trained export.

## Consequences

- The verdict is "compared with how the policy would continue", and the ranges net reads
  human hands less well than bot hands (ADR-0051). Both are stated to players.
- Phase 0 calibrates the bands on real matches before any UI: labels must agree across
  seeds and a person must agree with the biggest flagged moves.

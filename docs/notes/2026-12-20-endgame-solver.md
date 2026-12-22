# Exact solver for the last two seats: is it worth it? (2026-12-20)

**Verdict: yes.** Measured with throwaway code (`rust/core/src/endgame.rs` and `rust/core/src/bin/endgame_test.rs` at commit 846c65c). Built afterwards as [ADR-0052](../adr/0052-grandmaster-solves-the-last-two-seats.md).

With two seats left they are always opponents (two partners out first is a Slam and ends the Round), and the other hand is exactly the Unseen Cards. So it is a finite two-player zero-sum game with open cards: every position has an exact value and at least one best move, leading or following. The solver is alpha-beta over `Round`, so Bomb Windows, the Dragon gift and wishes are the engine's own; values are final score differences.

Net `cotrain_v8_rulesfix_iter37376`. Endings come from Master self-play; from the first state with two (or three) seats left, the same ending is finished by every pairing. Points per Round (Rounds without such an ending count as 0), mean of both teams, 95% interval.

## Two seats left

About 75% of Rounds get there, with a median of 13 cards in the two hands together.

| Comparison | Rounds | Points per Round |
|---|---|---|
| Solver vs Grandmaster, over Grandmaster vs itself | 7,404 | +1.33 ± 0.16 |
| same, new deals | 5,000 | +1.34 ± 0.19 |
| Solver that keeps Grandmaster's move when it is exactly best | 5,000 | **+1.45 ± 0.19** |
| Solver vs Master, over Master vs itself | 7,404 | +2.83 ± 0.24 |
| Against the human-imitation net: solver minus Grandmaster | 7,404 / 5,000 | +0.25 ± 0.17 / +0.23 ± 0.20 |
| same, first best move instead of the net's favourite | 7,404 / 5,000 | -0.35 ± 0.21 / -0.21 ± 0.23 |
| same, keeping Grandmaster's move when exactly best | 5,000 | **+0.53 ± 0.16** |

- Grandmaster makes a move that is not exactly best in 2.7 to 3.1% of these Decisions (1.5 to 1.7% leading, 3.7 to 4.3% following), costing about 35 points each time. Counting only Decisions where the choice matters: 3.0% leading, 8.7% following.
- In 76% of Decisions several moves are equally good against perfect play. Which one is chosen decides what a fallible opponent gives away.
- Solve time on a busy i9-9900K core: median 0.4 ms, 91% under 100 ms, 98% under 1 s, worst 14 s; 16 of 9,284 endings passed the 20M-node limit and are left out. Serving needs a node and memory limit with Grandmaster as fallback.
- Counting endings above a node limit as no gain (+1.45 version): 100k nodes (at most 65 ms) keeps +0.91 and covers 88%; 1M nodes (at most 0.6 s) keeps **+1.23 ± 0.18** and covers 97%; 3M nodes (at most 1.7 s) keeps +1.38.
- The gain sits in the larger endings: 17 or more cards give +1.02 of the +1.45.
- Checks: solver against solver gave the minimax value in every solved ending, and no solver variant ever ended below it.
- The 7,404-Round run was planned as 12,000; it ran out of its 8 GB container because the tables were unbounded. Only the four Rounds in progress were lost.
- Grandmaster's 64 deals are all the same deal here, so it needs one.

## Three seats left (2,500 Rounds)

The hidden cards are split over two hands. 20 deals from the ranges net were each solved with open hands, for positions of at most 15 cards.

- One move was best in all 20 deals in 91% of 4,630 Decisions: 94% leading, 89% following. Grandmaster played a different move in 9% of all Decisions although such a move existed. Without the Decisions where every move ties in every deal (24%): 92% leading, 86% following, and Grandmaster differs in 12%.
- This is agreement, not proof: in each solve every seat sees every hand, and 20 deals are not all deals.
- Playing that move when there is one: **+0.58 ± 0.33** per Round on top of the two-seat solver; together +1.94 ± 0.43 over Grandmaster (the two-seat part here: +1.36 ± 0.28).
- Larger positions are too slow: with hands open, 47% of the positions at the start of this phase did not finish in 3M nodes.

## Is an exact line always the best outcome?

Against perfect play, yes: with two seats left one always exists, leading or following, and guarantees its value. Against an opponent who errs it is only a floor: a best move picked without care did worse than Grandmaster against the human-imitation net. Keep the guarantee, and let Grandmaster choose among the equally good moves. With three or four seats left there is no such guarantee in general, only agreement between deals.

## Relation to ADR-0032

ADR-0032 forced a Guaranteed Out only for callers and live Slams, and was neutral within about ± 7 points. This solver maximises points instead of going out, covers every move, and is measured on paired endings, so it can see effects of this size.

## Not measured

Real human opponents, and a full seat-swapped Grandmaster match (the ship check). Endings came from Master, not Grandmaster, self-play. Also open: how much of the gain a Grandmaster that compares every legal move without its 10-point bar would already get.
